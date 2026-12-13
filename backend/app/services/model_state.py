"""Lazy, thread-safe model holder with an explicit availability state.

States: ``not_loaded`` (assets present, loads on first use), ``loading``, ``ready``,
``missing_checkpoint`` / ``not_configured`` / ``dependency_missing`` (cannot load), ``error``
(load attempted and failed). A model is never replaced by a randomly initialised one.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Generic, Optional, Tuple, TypeVar

from ..core.errors import ModelUnavailableError
from ..core.logging import redact

log = logging.getLogger(__name__)
T = TypeVar("T")

Precheck = Callable[[], Optional[Tuple[str, str]]]                                            


class LazyModel(Generic[T]):
    def __init__(self, name: str, loader: Callable[[], T], precheck: Precheck) -> None:
        self.name = name
        self._loader = loader
        self._precheck = precheck
        self._lock = threading.Lock()
        self._obj: Optional[T] = None
        self._state = "not_loaded"
        self._message = ""
        self._loaded_at: Optional[float] = None
        self._load_seconds: Optional[float] = None

    @property
    def loaded(self) -> Optional[T]:
        return self._obj

    def availability(self) -> Tuple[str, str]:
        """Current state without triggering a load."""
        if self._obj is not None:
            return "ready", self._message or "Loaded and verified."
        if self._state == "loading":
            return "loading", "Model is loading."
        problem = self._precheck()
        if problem:
            return problem
        if self._state == "error":
            return "error", self._message
        return "not_loaded", "Assets found; the model loads on first use."

    def get(self) -> T:
        if self._obj is not None:
            return self._obj
        with self._lock:
            if self._obj is not None:
                return self._obj
            problem = self._precheck()
            if problem:
                self._state, self._message = problem
                raise ModelUnavailableError(f"{self.name} is unavailable: {problem[1]}",
                                            details={"state": problem[0]})
            self._state = "loading"
            t0 = time.time()
            try:
                obj = self._loader()
            except ModelUnavailableError as exc:
                self._state, self._message = "error", exc.message
                raise
            except Exception as exc:                
                log.exception("%s failed to load", self.name)
                self._state = "error"
                self._message = redact(f"{type(exc).__name__}: {exc}")[:600]
                raise ModelUnavailableError(f"{self.name} failed to load: {self._message}",
                                            details={"state": "error"}) from exc
            self._obj = obj
            self._state = "ready"
            self._message = "Loaded and verified."
            self._loaded_at = time.time()
            self._load_seconds = round(time.time() - t0, 1)
            log.info("%s loaded in %.1fs", self.name, self._load_seconds)
            return obj

    def reset(self) -> None:
        with self._lock:
            self._obj = None
            self._state, self._message = "not_loaded", ""

    def info(self) -> Dict[str, Any]:
        state, message = self.availability()
        return {"state": state, "available": state in ("ready", "not_loaded", "loading"),
                "loaded": self._obj is not None, "message": message, "load_seconds": self._load_seconds}
