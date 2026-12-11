import pytest
import torch

from src.pretrain_procedure import DualMetricScheduler


def test_scheduler_waits_for_both_metrics_to_plateau():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = DualMetricScheduler(optimizer, patience=1, threshold=0.0, factor=0.1)

    scheduler.step(2.0, 2.0)
    scheduler.step(1.0, 2.0)
    scheduler.step(0.5, 2.0)
    assert optimizer.param_groups[0]['lr'] == 0.1

    scheduler.step(0.5, 2.0)
    scheduler.step(0.5, 2.0)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(0.01)


def test_scheduler_respects_min_lr():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = DualMetricScheduler(optimizer, patience=0, threshold=0.0, factor=0.1,
                                    min_lr=0.05)

    for _ in range(20):
        scheduler.step(1.0, 1.0)

    assert optimizer.param_groups[0]['lr'] == pytest.approx(0.05)


def test_relative_threshold_scales_with_the_metric():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    # 1% relative: on a loss of ~0.07 this asks for a 7e-4 drop, not 1e-2.
    scheduler = DualMetricScheduler(optimizer, patience=1, threshold=1e-2,
                                    threshold_mode='rel', factor=0.1)

    scheduler.step(0.0700, 0.0700)
    # A 1.4% drop is real progress under a relative threshold; an absolute
    # threshold of 1e-2 would have dismissed it as a plateau.
    scheduler.step(0.0690, 0.0690)
    assert scheduler.bad_train_epochs == 0
    assert scheduler.bad_val_epochs == 0


def test_validate_model_dataset_censored_and_batched():
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from src.pretrain_procedure import validate_model_dataset

    class _StubModel(torch.nn.Module):
        def __init__(self, preds):
            super().__init__()
            self.preds = preds

        def forward(self, x, edge_index, edge_attr, batch):
            # Return pre-assigned log1p predictions keyed by first node feature
            idx = x[torch.cumsum(torch.bincount(batch), 0) - torch.bincount(batch), 0].long()
            return [{"output_type": "cardinality", "output": self.preds[idx].unsqueeze(1)}]

    # 3 graphs: empty with negative pred (-3.0), empty with positive pred (+2.0), non-empty (y=e^4-1) with outlier pred (100.0)
    preds = torch.tensor([-3.0, 2.0, 4.0])
    ys = [0.0, 0.0, float(torch.expm1(torch.tensor(4.0)))]
    graphs = [
        Data(x=torch.tensor([[float(i)]]), edge_index=torch.zeros((2, 0), dtype=torch.long),
             edge_attr=torch.zeros((0, 1)), y=torch.tensor([ys[i]]), query=f"q{i}", type="t")
        for i in range(3)
    ]
    model = _StubModel(preds)
    loss_fn = torch.nn.L1Loss(reduction="mean")

    # Batched (2 + 1 partial batch) must match batch_size=1 exactly
    cen_bs1, mae_bs1, q_bs1, _, _ = validate_model_dataset(
        model, DataLoader(graphs, batch_size=1), loss_fn, "cpu", print_top_k=0, censored_loss=True)
    cen_bs2, mae_bs2, q_bs2, _, _ = validate_model_dataset(
        model, DataLoader(graphs, batch_size=2), loss_fn, "cpu", print_top_k=0, censored_loss=True)
    assert cen_bs1 == pytest.approx(2.0 / 3.0)       # (-3.0 on y=0 -> 0 loss, +2.0 -> 2.0, exact 4.0 -> 0.0)
    assert cen_bs2 == pytest.approx(cen_bs1)
    assert mae_bs2 == pytest.approx(mae_bs1)
    assert q_bs2 == pytest.approx(q_bs1)

    unc_bs2, _, _, _, _ = validate_model_dataset(
        model, DataLoader(graphs, batch_size=2), loss_fn, "cpu", print_top_k=0, censored_loss=False)
    assert unc_bs2 == pytest.approx((3.0 + 2.0 + 0.0) / 3.0)

    # Large outlier prediction must not overflow expm1 to inf
    overflow_model = _StubModel(torch.tensor([100.0, -3.0, 4.0]))
    _, mae_ov, q_ov, _, _ = validate_model_dataset(
        overflow_model, DataLoader(graphs, batch_size=2), loss_fn, "cpu", print_top_k=0, censored_loss=True)
    assert torch.isfinite(torch.tensor(mae_ov)) and torch.isfinite(torch.tensor(q_ov))