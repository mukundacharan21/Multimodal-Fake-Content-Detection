"""Process-wide guard for model inference.

PyTorch (image) and TensorFlow (video) share one process and possibly one GPU. A bounded
semaphore keeps the number of simultaneous heavy inferences at ``MAX_CONCURRENT_INFERENCE``
(default 1) so concurrent requests cannot exhaust GPU memory. Text verification is network
bound (LLM + web search) and does not take this slot.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator, Optional

from .errors import ServiceBusyError

_lock = threading.Lock()
_semaphore: Optional[threading.BoundedSemaphore] = None
_active = 0
_active_lock = threading.Lock()


def configure(max_concurrent: int) -> None:
    global _semaphore
    with _lock:
        _semaphore = threading.BoundedSemaphore(max(1, int(max_concurrent)))


def _sem() -> threading.BoundedSemaphore:
    global _semaphore
    with _lock:
        if _semaphore is None:
            _semaphore = threading.BoundedSemaphore(1)
        return _semaphore


def active_inferences() -> int:
    return _active


@contextmanager
def inference_slot(timeout: Optional[float] = None, what: str = "inference") -> Iterator[None]:
    """Acquire an inference slot or raise ServiceBusyError after ``timeout`` seconds."""
    global _active
    sem = _sem()
    acquired = sem.acquire(timeout=timeout) if timeout is not None else sem.acquire()
    if not acquired:
        raise ServiceBusyError(
            f"The server is busy with another model inference; {what} could not start within "
            f"{int(timeout or 0)} s. Please retry shortly."
        )
    with _active_lock:
        _active += 1
    try:
        yield
    finally:
        with _active_lock:
            _active -= 1
        sem.release()
