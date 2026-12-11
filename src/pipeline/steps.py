"""Step registry and step plan.

A step has a name, the steps it needs, and optionally a method (None = shared step). The plan for one invocation:
- the steps of the config's methods plus the shared steps (`--only m`: m's steps and what they need, nothing else);
- in dependency order, ties broken by registration order;
- `--from s`: s and every selected step that depends on it, directly or not, are forced to rerun.
Whether a step that is not forced runs is decided against its marker (runner.py).
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[Any], None]                     # run(ctx); raises on failure
    needs: tuple = ()
    method: Optional[str] = None                   # None: shared step
    check: Optional[Callable[[Any], None]] = None  # check(ctx) after run: raises if the outputs are wrong
    inputs: Optional[Callable[[dict], Any]] = None  # config slice recorded in the marker; a change reruns the step
    after: tuple = ()      # marker globs of another command (e.g. "generate_*"): one finished later reruns the step


class Registry:
    def __init__(self):
        self._steps = {}

    def add(self, step):
        if step.name in self._steps:
            raise PlanError(f"step '{step.name}' registered twice")
        self._steps[step.name] = step
        return step

    def step(self, name, needs=(), method=None, check=None, inputs=None, after=()):
        """Decorator form: @registry.step("stats", needs=("splits",))."""
        def wrap(fn):
            self.add(Step(name, fn, tuple(needs), method, check, inputs, tuple(after)))
            return fn
        return wrap

    def __getitem__(self, name):
        return self._steps[name]

    def __contains__(self, name):
        return name in self._steps

    def names(self):
        return list(self._steps)

    def plan(self, methods, only=None, from_step=None):
        """Returns (ordered steps, set of forced step names)."""
        for s in self._steps.values():
            for n in s.needs:
                if n not in self._steps:
                    raise PlanError(f"step '{s.name}' needs unknown step '{n}'")

        active = {n for n, s in self._steps.items() if s.method is None or s.method in methods}
        if only is not None:
            if only not in methods:
                raise PlanError(f"--only {only}: not among the config's methods {list(methods)}")
            selected = self._closure({n for n in active if self._steps[n].method == only})
        else:
            selected = self._closure(active)
        inactive_needed = selected - active
        if inactive_needed:
            raise PlanError(f"steps {sorted(inactive_needed)} are needed but belong to methods not in the config")

        order = self._topo(selected)
        forced = set()
        if from_step is not None:
            if from_step not in self._steps:
                raise PlanError(f"--from {from_step}: no such step; steps: {self.names()}")
            if from_step not in selected:
                raise PlanError(f"--from {from_step}: not in this plan ({[s.name for s in order]})")
            forced = {from_step}
            for s in order:                      # dependency order: one pass reaches every descendant
                if any(n in forced for n in s.needs):
                    forced.add(s.name)
        return order, forced

    def _closure(self, names):
        out, stack = set(), list(names)
        while stack:
            n = stack.pop()
            if n not in out:
                out.add(n)
                stack.extend(self._steps[n].needs)
        return out

    def _topo(self, selected):
        rank = {n: i for i, n in enumerate(self._steps)}
        remaining = {n: set(self._steps[n].needs) for n in selected}
        order = []
        while remaining:
            ready = sorted((n for n, deps in remaining.items() if not deps), key=rank.get)
            if not ready:
                raise PlanError(f"dependency cycle among {sorted(remaining)}")
            n = ready[0]
            order.append(self._steps[n])
            del remaining[n]
            for deps in remaining.values():
                deps.discard(n)
        return order
