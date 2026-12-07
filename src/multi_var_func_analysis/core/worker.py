"""Run SymPy-heavy work in a separate process with a time limit.

Some SymPy calls (limit, simplify) can run for minutes on unlucky inputs, and a thread
cannot be stopped. A process can: on timeout the pool is killed and recreated.
"""

import multiprocessing as mp
import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing.pool import Pool
from threading import Lock
from typing import Any

_PRELOAD = [
    "sympy",
    "multi_var_func_analysis.core.limits",
    "multi_var_func_analysis.core.differentiability",
    "multi_var_func_analysis.core.extrema",
    "multi_var_func_analysis.core.implicit",
]


class ComputationTimeout(RuntimeError):
    pass


@contextmanager
def _neutral_main() -> Iterator[None]:
    """New worker processes re-import the parent's ``__main__``. Under Streamlit that can be
    ``app.py``, which must not run inside a worker, so hide it while the processes start."""
    real = sys.modules["__main__"]
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        sys.modules["__main__"] = real


class TimeLimitedWorker:
    def __init__(self, processes: int = 2) -> None:
        self._ctx = mp.get_context("forkserver")
        self._ctx.set_forkserver_preload(_PRELOAD)
        self._processes = processes
        self._pool: Pool | None = None
        self._lock = Lock()

    def _get_pool(self) -> Pool:
        with self._lock:
            if self._pool is None:
                with _neutral_main():
                    self._pool = self._ctx.Pool(self._processes)
            return self._pool

    def run(self, func: Callable[..., Any], *args: Any, timeout: float) -> Any:
        """Call ``func(*args)`` in a worker process; ``func`` must be a module-level function."""
        pool = self._get_pool()
        result = pool.apply_async(func, args)
        try:
            return result.get(timeout)
        except mp.TimeoutError:
            with self._lock:
                pool.terminate()
                if self._pool is pool:
                    self._pool = None
            raise ComputationTimeout from None
