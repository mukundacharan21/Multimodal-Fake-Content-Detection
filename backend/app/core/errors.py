"""Structured error types. Every API error is returned as
``{"error": {"code": str, "message": str, "details": any}}``."""

from __future__ import annotations

from typing import Any, Optional


class AppError(Exception):
    status_code: int = 400
    code: str = "BAD_REQUEST"

    def __init__(self, message: str, *, details: Any = None, code: Optional[str] = None,
                 status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code

    def to_dict(self) -> dict:
        out = {"code": self.code, "message": self.message}
        if self.details is not None:
            out["details"] = self.details
        return out


class InvalidInputError(AppError):
    status_code = 422
    code = "INVALID_INPUT"


class UnsupportedMediaError(AppError):
    status_code = 415
    code = "UNSUPPORTED_MEDIA_TYPE"


class FileTooLargeError(AppError):
    status_code = 413
    code = "FILE_TOO_LARGE"


class CorruptedFileError(AppError):
    status_code = 422
    code = "CORRUPTED_FILE"


class NotFoundError(AppError):
    status_code = 404
    code = "NOT_FOUND"


class ModelUnavailableError(AppError):
    """A checkpoint, dependency or credential needed by an engine is missing or failed to load."""

    status_code = 503
    code = "MODEL_UNAVAILABLE"


class ServiceBusyError(AppError):
    status_code = 503
    code = "SERVICE_BUSY"


class InferenceError(AppError):
    status_code = 500
    code = "INFERENCE_FAILED"
