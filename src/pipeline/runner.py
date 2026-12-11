"""Runs a step plan with markers and logs (PIPELINE_SPEC section 3).

Marker `<root>/.done/<step>`: JSON with time, inputs (the step's config slice), git commit. A step runs when
- it is forced (`--from`),
- it has no marker,
- its recorded inputs differ from the config's,
- a step it needs runs in this invocation, or finished after it (its marker is newer); the same for markers of
  another command named by `Step.after` (prepare's `splits` after generate's `generate_<shape>`).
Before a step runs its marker is removed, so a failed step is not done and the next invocation resumes there.
Output of a step goes to `<root>/logs/<step>.log` (appended) and to stdout.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class StepFailed(RuntimeError):
    pass


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _jsonable(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Context:
    """What a step's run/check sees: the config, the dataset root, and a log that also goes to stdout."""

    def __init__(self, cfg, step, log_file, echo=True):
        self.cfg = cfg
        self.root = Path(cfg["root"])
        self.step = step
        self._log_file = log_file
        self._echo = echo

    def path(self, *parts):
        return self.root.joinpath(*parts)

    def method_dir(self, method=None):
        return self.root / "methods" / (method or self.step.method)

    def log(self, msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}\n"
        self._log_file.write(line)
        self._log_file.flush()
        if self._echo:
            sys.stdout.write(f"  {self.step.name}: {msg}\n")

    def run_cmd(self, cmd, cwd=REPO, env=None, stamp=False):
        """Runs a subprocess with its output streamed into the step's log; raises StepFailed on a non-zero exit.
        `stamp`: each line gets the seconds since the start, to time the phases of a long command."""
        self.log("$ " + " ".join(map(str, cmd)))
        # tqdm bars: one line every minute in the log instead of ten a second
        full_env = {**os.environ, "TQDM_MININTERVAL": "60", "PYTHONUNBUFFERED": "1", **(env or {})}
        proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=full_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        started = time.time()
        for line in proc.stdout:
            if stamp:
                line = f"[+{time.time() - started:8.1f}s] {line}"
            self._log_file.write(line)
            if self._echo:
                sys.stdout.write("    " + line)
        self._log_file.flush()
        code = proc.wait()
        if code != 0:
            raise StepFailed(f"command exited with {code}: {' '.join(map(str, cmd))}")


class Runner:
    def __init__(self, cfg, registry, echo=True):
        self.cfg = cfg
        self.registry = registry
        self.root = Path(cfg["root"])
        self.echo = echo

    # markers ---------------------------------------------------------------------------------------------------
    def marker_path(self, name):
        return self.root / ".done" / name

    def read_marker(self, name):
        p = self.marker_path(name)
        if not p.exists():
            return None
        with open(p) as f:
            return json.load(f)

    def _inputs(self, step):
        return _jsonable(step.inputs(self.cfg)) if step.inputs else None

    def _write_marker(self, step, started):
        p = self.marker_path(step.name)
        p.parent.mkdir(parents=True, exist_ok=True)
        inputs = self._inputs(step)
        now = time.time()
        marker = {"step": step.name, "time": datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                  "finished": now, "seconds": round(now - started, 1), "inputs": inputs,
                  "inputs_digest": _digest(inputs), "git_commit": git_commit(),
                  "config": self.cfg.get("config_path")}
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(marker, f, indent=2)
        tmp.replace(p)

    # plan ------------------------------------------------------------------------------------------------------
    def status(self, only=None, from_step=None):
        """[(step, reason or None)]: reason says why the step runs, None means it is done."""
        order, forced = self.registry.plan(self.cfg["methods"], only=only, from_step=from_step)
        runs, out = set(), []
        for step in order:
            marker = self.read_marker(step.name)
            reason = None
            if step.name in forced:
                reason = "--from"
            elif marker is None:
                reason = "not done"
            elif marker.get("inputs_digest") != _digest(self._inputs(step)):
                reason = "inputs changed"
            elif any(n in runs for n in step.needs):
                reason = "a step it needs reruns"
            else:
                upstream = list(step.needs) + [m.name for g in step.after for m in sorted(self.root.glob(f".done/{g}"))
                                                 if m.suffix != ".tmp"]
                for n in upstream:
                    dep = self.read_marker(n)
                    if dep is not None and dep["finished"] > marker["finished"]:
                        reason = f"'{n}' is newer"
                        break
            if reason is not None:
                runs.add(step.name)
            out.append((step, reason))
        return out

    def describe(self, only=None, from_step=None):
        lines = [f"dataset {self.cfg['dataset']}, root {self.root}, methods {self.cfg['methods']}"
                 + (f", only {only}" if only else "")]
        for step, reason in self.status(only=only, from_step=from_step):
            owner = step.method or "shared"
            if reason is None:
                when = self.read_marker(step.name)["time"]
                lines.append(f"  done  {step.name:<24} {owner:<7} ({when})")
            else:
                lines.append(f"  run   {step.name:<24} {owner:<7} ({reason})")
        return "\n".join(lines)

    # execution -------------------------------------------------------------------------------------------------
    def run(self, only=None, from_step=None):
        """Runs every step that is not done; stops at the first failure. Returns the names of the steps run."""
        plan = self.status(only=only, from_step=from_step)
        ran = []
        for step, reason in plan:
            if reason is None:
                continue
            self._run_step(step, reason)
            ran.append(step.name)
        return ran

    def _run_step(self, step, reason):
        marker = self.marker_path(step.name)
        if marker.exists():
            marker.unlink()
        log_path = self.root / "logs" / f"{step.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.echo:
            print(f"== {step.name} ({reason}), log {log_path}", flush=True)
        started = time.time()
        with open(log_path, "a") as log_file:
            ctx = Context(self.cfg, step, log_file, echo=self.echo)
            ctx.log(f"start ({reason}), git {git_commit()}, config {self.cfg.get('config_path')}")
            try:
                step.run(ctx)
                if step.check is not None:
                    ctx.log("checking outputs")
                    step.check(ctx)
            except Exception as e:
                log_file.write(traceback.format_exc())
                ctx.log(f"FAILED after {time.time() - started:.1f}s: {e}")
                raise StepFailed(f"step '{step.name}' failed: {e} (log {log_path})") from e
            ctx.log(f"done in {time.time() - started:.1f}s")
        self._write_marker(step, started)
