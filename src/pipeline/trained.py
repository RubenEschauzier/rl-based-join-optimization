"""`methods/<method>/trained.json`: what train produced and evaluate reads (PIPELINE_SPEC section 7).

One entry per trained model, keyed by its name (`ours`, `gnce_drop`, `gnce_censored`, `fice_drop`, ...):
run directory, checkpoint, best epoch and validation metrics. Each train step writes only its own entry.
"""
import datetime
import json
from pathlib import Path

from src.pipeline.runner import git_commit


def trained_path(root, method):
    return Path(root) / "methods" / method / "trained.json"


def read_trained(root, method):
    path = trained_path(root, method)
    return json.loads(path.read_text()) if path.exists() else {}


def record_trained(root, method, name, entry):
    """Writes `entry` under `name`, keeping the other models' entries."""
    path = trained_path(root, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = read_trained(root, method)
    data[name] = {**entry, "time": datetime.datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)
    return data[name]


def drop_trained(root, method, name):
    """Removes `name`'s entry (before its step reruns: a failed run leaves no stale entry)."""
    path = trained_path(root, method)
    data = read_trained(root, method)
    if data.pop(name, None) is not None:
        path.write_text(json.dumps(data, indent=2, default=str))


def require_prepared(ctx, steps):
    """Train reads prepare's outputs: fail early when one of prepare's steps has no marker."""
    missing = [s for s in steps if not (ctx.root / ".done" / s).exists()]
    if missing:
        raise RuntimeError(f"prepare is not done for {missing}: run python -m src.pipeline.prepare --config "
                           f"{ctx.cfg.get('config_path')} first")


def new_run_dir(parent, before, pattern="*"):
    """The one directory under `parent` that matches `pattern` and was not in `before`."""
    after = {p for p in Path(parent).glob(pattern) if p.is_dir()}
    new = sorted(after - set(before))
    if len(new) != 1:
        raise RuntimeError(f"expected one new run directory under {parent}, found {[str(p) for p in new]}")
    return new[0]


def run_dirs(parent, pattern="*"):
    return {p for p in Path(parent).glob(pattern) if p.is_dir()} if Path(parent).exists() else set()


QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)


def qerror_summary(est, truth):
    """q-error as E1 reports it (src/supervised_value_estimation/amortized_dp/qerror_report.py): max(e/t, t/e) with
    e and t clamped to >= 1 row, over non-empty truths; empty truths only as the share of estimates <= 1 row."""
    import numpy as np
    est, truth = np.asarray(est, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    out = {"n": int(len(truth)), "empty": int((truth == 0).sum())}
    nz = truth > 0
    if nz.any():
        e, t = np.maximum(est[nz], 1.0), truth[nz]
        q = np.maximum(e / t, t / e)
        out.update({f"p{int(x * 100)}": float(np.quantile(q, x)) for x in QUANTILES})
        out["max"] = float(q.max())
        out["underestimates"] = float(np.mean(e < t))
    if (~nz).any():
        out["empty_est_le1"] = float(np.mean(est[~nz] <= 1))
    return out


def format_qerror(s):
    qs = " ".join(f"p{int(x * 100)} {s[f'p{int(x * 100)}']:.1f}" for x in QUANTILES if f"p{int(x * 100)}" in s)
    return f"{s['n']} ({s['empty']} empty): {qs}" + (f", empty est<=1 {s['empty_est_le1']:.2f}"
                                                      if "empty_est_le1" in s else "")
