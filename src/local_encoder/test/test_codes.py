"""Residual quantiser (spec test 5) and the encoder with codes."""
import pytest
import torch
from sklearn.cluster import KMeans

from src.local_encoder.codes import ResidualVQ
from src.local_encoder.entities import LocalGraphCollate
from src.local_encoder.model import LocalHubEncoder
from src.local_encoder.test.test_entities import HIDDEN, _examples, _inputs, setup  # noqa: F401 (setup is a fixture)
from src.local_encoder.test.toy import toy  # noqa: F401
from src.quotient_encoder.joint_model import JointQuotientEstimator
from src.quotient_encoder.test.test_model import _decoder

CODES = {"M_train": [2, 4], "M_eval": 4, "commitment": 0.25, "literal_codewords": 32}


@pytest.fixture(scope="module")
def trained():
    torch.manual_seed(0)
    centres = 3 * torch.randn(40, 16)
    sample = lambda n: centres[torch.randint(40, (n,))] + 0.5 * torch.randn(n, 16)
    vq = ResidualVQ(16, stages=6, codewords=64)
    for _ in range(400):
        vq(sample(100), 6)
    return vq.eval(), sample(2000), sample(5000)


def test_more_stages_reduce_the_error(trained):
    vq, z, _ = trained
    errors = [float((z - vq.decode(vq.encode(z, M))).pow(2).mean() / z.pow(2).mean()) for M in range(7)]
    assert errors[0] == 1 and all(b < a for a, b in zip(errors, errors[1:]))


def test_as_good_as_residual_kmeans(trained):
    vq, z, train = trained
    residual, train = z.numpy(), train.numpy()
    for M in range(1, 7):
        kmeans = KMeans(64, init="random", n_init=1, random_state=0).fit(train)
        train = train - kmeans.cluster_centers_[kmeans.labels_]
        residual = residual - kmeans.cluster_centers_[kmeans.predict(residual)]
        if M > 1:                                                       # one stage alone is somewhat worse
            assert (z - vq.decode(vq.encode(z, M))).pow(2).mean() < 1.3 * (residual ** 2).mean()


def test_codes_are_prefixes_and_decode_to_the_forward(trained):
    vq, z, _ = trained
    codes = vq.encode(z)
    assert codes.shape == (len(z), 6) and 0 <= codes.min() and codes.max() < 64
    for M in (1, 3, 6):
        assert torch.equal(vq.encode(z, M), codes[:, :M])
        assert torch.allclose(vq(z, M)[0], vq.decode(codes[:, :M]), atol=1e-6)
    assert vq(z, None)[0] is z
    before = vq.codebook.clone()
    vq(z, 6)
    assert torch.equal(before, vq.codebook)                             # evaluation does not move the codebooks


def test_all_codewords_are_used(trained):
    vq, z, _ = trained
    assert len(vq.encode(z)[:, 0].unique()) > 40 and (vq.count >= 0.9).all()


def test_straight_through_gradient():
    torch.manual_seed(0)
    vq = ResidualVQ(8, stages=2, codewords=4)
    vq(torch.randn(50, 8), 2)
    z, w = torch.randn(10, 8, requires_grad=True), torch.randn(10, 8)
    z_hat, loss = vq(z, 2)
    grad, = torch.autograd.grad((z_hat * w).sum(), z, retain_graph=True)
    assert torch.allclose(grad, w)
    grad, = torch.autograd.grad(loss, z)
    assert torch.allclose(grad, 2 * (z - z_hat).detach() / z.numel(), atol=1e-6)
    assert not list(vq.parameters())


@pytest.mark.parametrize("n", [0, 1, 3])
def test_small_batches(n):
    vq = ResidualVQ(8, stages=2, codewords=4)
    for M in (None, 2):
        z, loss = vq(torch.randn(n, 8), M)
        assert z.shape == (n, 8) and loss.isfinite()
    assert vq.codebook.isfinite().all()


def test_estimator_with_codes(setup, tmp_path):
    g, _, directory, _, block, hubs = setup
    torch.manual_seed(0)
    encoder = LocalHubEncoder(directory, hidden=HIDDEN, layers=2, codes=CODES)
    model = JointQuotientEstimator(encoder, _decoder(tmp_path), embed_slice=(8, 8 + HIDDEN),
                                   pred_pairs_path=directory / "pred_pairs.npz")
    batch = LocalGraphCollate(g, block, hubs, (5, 5))(_examples())
    for _ in range(3):
        model.zero_grad()
        (model(batch)[0]["output"].sum() + encoder.aux_loss).backward()
    assert encoder.aux_loss > 0
    for module in ("gnn", "local.layer1", "local.layer2", "local.hub_head", "literal_head"):
        assert any(p.grad.abs().sum() > 0 for p in encoder.get_submodule(module).parameters()), module

    # The estimator reads only the codes: H_V is the sum of the codewords.
    encoder.eval()
    x = _inputs(setup, range(g.n_entities))
    with torch.no_grad():
        H_S, H_R = encoder.encode_quotient()
        z = encoder.local(x.local, H_S, H_R)
        decoded = encoder.codes.decode(encoder.codes.encode(z, 4))
        light = x.state < len(z)
        assert torch.allclose(encoder.encode_inputs(x, H_S, H_R)[light], decoded[x.state[light]], atol=1e-6)
