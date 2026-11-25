"""Call-tree profiler.

Every function in the instrumented modules is wrapped once. While a ``Profiler`` is
running a target, each wrapped call records a ``Frame`` holding the ``PerfCounter`` the
function returned (its own cost only), with the frames of its callees as children.
Outside a profiling run the wrappers just call through.
"""

import functools
import importlib
import types
from dataclasses import dataclass, field
from typing import List, Optional

from simfhe.perf_counter import PerfCounter

INSTRUMENTED_MODULES = [
    "simfhe.poly",
    "simfhe.evaluator",
    "simfhe.fft",
    "simfhe.eval_sine",
    "simfhe.poly_eval",
    "simfhe.bootstrap",
    "simfhe.workloads.micro_benchmarks",
    "simfhe.workloads.logistic_regression",
]

_active: Optional["Profiler"] = None  # the profiler currently recording, if any
_instrumented = False


@dataclass
class Frame:
    name: str
    stats: Optional[PerfCounter] = None
    children: List["Frame"] = field(default_factory=list)


def _record_calls(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        profiler = _active
        if profiler is None:
            return f(*args, **kwargs)
        frame = Frame(name=f.__name__)
        if profiler.stack:
            profiler.stack[-1].children.append(frame)
        profiler.stack.append(frame)
        try:
            frame.stats = f(*args, **kwargs)
        finally:
            profiler.stack.pop()
        profiler.data = frame  # after the outermost call returns, this is the root
        return frame.stats

    return wrapper


def _instrument_modules():
    """Wrap every function defined in the instrumented modules (only once)."""
    global _instrumented
    if _instrumented:
        return
    for module_name in INSTRUMENTED_MODULES:
        module = importlib.import_module(module_name)
        for name, obj in vars(module).copy().items():
            if isinstance(obj, types.FunctionType) and obj.__module__ == module_name:
                setattr(module, name, _record_calls(obj))
    _instrumented = True


def _resolve_module(name: str):
    """Find a module by full name or by its last components, e.g. "fft"."""
    for full_name in INSTRUMENTED_MODULES:
        if full_name == name or full_name.endswith("." + name):
            return importlib.import_module(full_name)
    return importlib.import_module(name)


class Profiler:
    def __init__(self, name: str):
        self.name = name
        self.stack: List[Frame] = []
        self.data: Optional[Frame] = None
        _instrument_modules()

    def record(self, fn, name: str = "record") -> Frame:
        """Run ``fn()`` and return a root Frame whose children are the profiled calls.

        Unlike ``profile``, ``fn`` need not be an instrumented function: everything it
        calls in the instrumented modules is recorded under one root, so
        ``report.accumulate`` gives the inclusive cost of the whole call.
        """
        global _active
        root = Frame(name=name, stats=PerfCounter())
        self.stack.append(root)
        previous, _active = _active, self
        try:
            fn()
        finally:
            _active = previous
            self.stack.pop()
        self.data = root
        return root

    def profile(self, target: str, *args, **kwargs):
        """Run ``target`` ("module.function") and store its call tree in ``self.data``."""
        global _active
        module_name, function_name = target.rsplit(".", 1)
        function = getattr(_resolve_module(module_name), function_name)
        previous, _active = _active, self
        try:
            function(*args, **kwargs)
        finally:
            _active = previous
