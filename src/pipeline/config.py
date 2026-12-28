"""Dataset config: one YAML per dataset, merged over the defaults below (PIPELINE_SPEC section 2).

Method blocks (`gnce: {...}`, `ours: {...}`) are merged over defaults that live in the method's code:
`method_config(cfg, "gnce", GNCE_DEFAULTS)`.
"""
import copy
from pathlib import Path

import yaml

KNOWN_METHODS = ("ours", "gnce", "fice", "qlever", "gcare", "e8f")
GENERATE_KINDS = ("ours", "import", "bgpgen")

DEFAULTS = {
    "graph": {"nt": None, "qlever_index": None, "endpoints": [],
              "cache": None},             # the parsed graph (graph.npz); default <root>/graph
    "generate": {"kind": "ours", "config": None, "source": None, "shapes": [], "per_shape": None, "hosts": []},
    "splits": {"heldout_templates": 0, "val": 0.1, "test": "generated", "seed": 0},
    "external_test": [],
    "labels": {"subquery_timeout_s": 15},
    # big_endpoint: the QLever instance (with more memory) for the per-predicate statistics, multiplicities and HLL
    # sketches (COUNT/SELECT DISTINCT over a whole predicate); default the first of graph.endpoints.
    # reuse: stats directories of another workload on the same graph, values taken over after a recounted sample
    "stats": {"big_endpoint": None, "reuse": []},
    "methods": ["ours", "gnce", "fice", "qlever"],
    "timeout_s": 60,
}

EXTERNAL_TEST_DEFAULTS = {"min_patterns": 1, "drop_variable_predicates": True, "count_timeout_s": 300}


class ConfigError(ValueError):
    pass


REPO = Path(__file__).resolve().parents[2]


def repo_path(path):
    """Relative paths in a config are relative to the repository, wherever the command is started from."""
    path = Path(path)
    return path if path.is_absolute() else REPO / path


def deep_merge(base, override):
    """Dicts merge key by key; any other value (lists included) in `override` replaces the one in `base`."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path, overrides=None):
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    cfg = deep_merge(DEFAULTS, raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["config_path"] = str(path.resolve())
    validate(cfg)
    cfg["root"] = repo_path(cfg["root"])
    if cfg["generate"].get("source"):
        source = cfg["generate"]["source"]
        cfg["generate"]["source"] = ({k: str(repo_path(v)) for k, v in source.items()} if isinstance(source, dict)
                                     else str(repo_path(source)))
    cfg["external_test"] = [{**deep_merge(EXTERNAL_TEST_DEFAULTS, t), "source": str(repo_path(t["source"]))}
                            for t in cfg["external_test"]]
    return cfg


def validate(cfg):
    for key in ("dataset", "root"):
        if not cfg.get(key):
            raise ConfigError(f"missing required key '{key}'")
    unknown = [m for m in cfg["methods"] if m not in KNOWN_METHODS]
    if unknown:
        raise ConfigError(f"unknown methods {unknown}; known: {list(KNOWN_METHODS)}")
    if len(set(cfg["methods"])) != len(cfg["methods"]):
        raise ConfigError(f"duplicate methods in {cfg['methods']}")
    kind = cfg["generate"]["kind"]
    if kind not in GENERATE_KINDS:
        raise ConfigError(f"generate.kind '{kind}' not in {list(GENERATE_KINDS)}")
    if kind == "import" and not cfg["generate"].get("source"):
        raise ConfigError("generate.kind 'import' needs generate.source")
    if cfg["splits"]["test"] not in ("generated", "none"):
        raise ConfigError(f"splits.test must be 'generated' or 'none', not '{cfg['splits']['test']}'")
    names = [t.get("name") for t in cfg["external_test"]]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ConfigError(f"external_test entries need unique names, got {names}")
    for t in cfg["external_test"]:
        if not t.get("source"):
            raise ConfigError(f"external_test '{t['name']}' needs a source")


def method_config(cfg, method, defaults):
    """The method's block from the dataset config, merged over the method's code defaults."""
    return deep_merge(defaults, cfg.get(method) or {})
