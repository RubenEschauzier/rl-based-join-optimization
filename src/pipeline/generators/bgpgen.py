"""generate.kind: bgpgen (PIPELINE_SPEC sections 2 and 11): BGPgen, the sampler GNCE and FICE use
(DE-TUM/rdf-subgraph-sampler, submodule external/bgpgen).

The command-line tool is the prebuilt Linux binary of release v2.0.0, downloaded on first use to `bgpgen.binary` and
checked against the release's SHA-256. The pinned submodule commit (63f5da8) is v2.0.0 plus a README change, so the
binary is the pinned code.

One step per shape of `generate.shapes`:
- star and path by size (`bgpgen.sizes`), every other shape by template (`bgpgen.templates`); the defaults are the
  sizes and the eight shapes of FICE's scripts/generate_queries.sbatch;
- `generate.per_shape` queries per shape, spread evenly over the sizes of star and path (one BGPgen run, which
  writes one file per size);
- BGPgen's output goes to queries/bgpgen/<shape>/, with peak memory and time in run.json (GNU time), then through
  importer.py into queries/statistics_based_<shape>.json; queries over BGPgen's counting budget (y = -1) go to
  queries/failed/.
"""
import hashlib
import json
import math
import re
import shutil
import time
import urllib.request
from pathlib import Path

from src.pipeline.config import REPO, method_config, repo_path
from src.pipeline.importer import failed_path, import_shape, kept_path

SUBMODULE = REPO / "external" / "bgpgen"
PINNED = "63f5da8"
RELEASE = "v2.0.0"
ASSET = "bgpgen-linux-x86_64"
SHA256 = "57f228886bc045c2347e2e6b1b6d872dbeafe5316727d2519861d4c1c69ec6d1"
URL = f"https://github.com/DE-TUM/rdf-subgraph-sampler/releases/download/{RELEASE}/{ASSET}"

FICE_SIZES = list(range(2, 11))
FICE_TEMPLATES = {     # external/fice/scripts/generate_queries.sbatch
    "cycle": "?a B ?b, ?b B ?c, ?c B ?a",
    "diamond": "?a B ?b, ?a B ?c, ?b B ?d, ?c B ?d",
    "flower": "?a B ?l1, ?a B ?l2, ?a B ?b, ?b B ?m1, ?b B ?c, ?c B ?r1, ?c B ?r2",
    "snowflake": "?center B ?a, ?center B ?b, ?center B ?c, ?center B ?d, ?a B ?l1, ?a B ?l2, ?b B ?r1, ?b B ?r2",
    "binary_tree": "?r B ?a, ?r B ?b, ?a B ?c, ?a B ?d, ?b B ?e, ?b B ?f",
    "path_star_ends": "?s B ?o, ?s2 B ?o, ?o B ?o2, ?o2 B ?z1, ?o2 B ?z2",
}

DEFAULTS = {
    "binary": "external/envs/bgpgen/bgpgen",
    "sizes": {"star": FICE_SIZES, "path": FICE_SIZES},
    "templates": FICE_TEMPLATES,
    "seed": 42,
    "threads": None,          # BGPgen's -j; default all cores
    "options": {},            # any other flag, e.g. {"p-start-end": 0.3, "card-budget": 50000000}
}


def settings(cfg):
    return method_config(cfg, "bgpgen", DEFAULTS)


def ensure_binary(cfg, log=print):
    """The release binary at `bgpgen.binary`, downloaded and checked on first use."""
    path = repo_path(settings(cfg)["binary"])
    if path.exists() and _sha256(path) == SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".download")
    log(f"downloading {URL}")
    urllib.request.urlretrieve(URL, tmp)
    digest = _sha256(tmp)
    if digest != SHA256:
        tmp.unlink()
        raise RuntimeError(f"{URL}: sha256 {digest}, release says {SHA256}")
    tmp.chmod(0o755)
    tmp.replace(path)
    return path


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runs(cfg, shape):
    """[(label, BGPgen arguments)] for one shape: star and path in one run over all sizes (one file per size, one
    load of the graph), any other shape by its template."""
    s, per_shape = settings(cfg), cfg["generate"]["per_shape"]
    if not per_shape:
        raise ValueError("generate.per_shape: how many queries per shape")
    if shape in ("star", "path"):
        sizes = s["sizes"][shape]
        num = math.ceil(per_shape / len(sizes))
        return [(shape, ["--shape", shape, *[a for n in sizes for a in ("--size", n)], "--num", num])]
    if shape not in s["templates"]:
        raise ValueError(f"bgpgen: no template for shape '{shape}'; set bgpgen.templates.{shape}")
    return [(shape, ["--shape", "complex", "--template", s["templates"][shape], "--num", per_shape])]


def raw_dir(queries_dir, shape):
    return Path(queries_dir) / "bgpgen" / shape


def generate_shape(ctx, shape):
    cfg, s = ctx.cfg, settings(ctx.cfg)
    nt = cfg["graph"].get("nt")
    if not nt or not repo_path(nt).exists():
        raise ValueError(f"bgpgen samples from N-Triples: graph.nt {nt!r} does not exist")
    binary = ensure_binary(cfg, log=ctx.log)
    out = raw_dir(ctx.path("queries"), shape)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    report = []
    for label, args in runs(cfg, shape):
        timing = out / f"{label}.time"
        cmd = ["/usr/bin/time", "-v", "-o", timing, binary, "--data", repo_path(nt), *args, "--seed", s["seed"],
               "--dataset", label, "--output-dir", out]
        if s["threads"]:
            cmd += ["-j", s["threads"]]
        for flag, value in s["options"].items():
            cmd += [f"--{flag}"] + ([] if value is True else [value])
        started = time.time()
        ctx.run_cmd(cmd, stamp=True)
        report.append({"run": label, "args": [str(a) for a in args], "seconds": round(time.time() - started, 1),
                       **_peak(timing.read_text())})
    (out / "run.json").write_text(json.dumps({"binary": f"{RELEASE}/{ASSET}", "seed": s["seed"], "runs": report},
                                             indent=1))
    files = sorted(str(f) for f in out.glob("*.json") if f.name != "run.json")
    if not files:
        raise RuntimeError(f"bgpgen wrote no query file to {out}")
    import_shape(cfg["generate"], shape, ctx.path("queries"), log=ctx.log, files={"kept": files, "failed": []},
                 source="bgpgen")


def _peak(text):
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    return {"peak_rss_gb": round(int(m.group(1)) / 1024 ** 2, 2)} if m else {}


def check_shape(ctx, shape):
    if not kept_path(ctx.path("queries"), shape).exists() and not failed_path(ctx.path("queries"), shape).exists():
        raise RuntimeError(f"no queries written for {shape}")


def inputs(cfg):
    return {"generate": cfg["generate"], "bgpgen": settings(cfg), "nt": cfg["graph"].get("nt")}
