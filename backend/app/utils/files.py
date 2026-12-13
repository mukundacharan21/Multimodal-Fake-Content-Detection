"""Upload handling: streamed size limits, random filenames, temporary directories and
content-based (magic byte) type checks. The client's filename and MIME type are never trusted."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import UploadFile

from ..core.errors import FileTooLargeError, InvalidInputError, UnsupportedMediaError

CHUNK = 1024 * 1024

IMAGE_FORMATS = {                                   
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
    "BMP": (".bmp", "image/bmp"),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}                            
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}                               


@dataclass
class StoredUpload:
    path: Path
    tmp_dir: Path
    original_name: str
    declared_mime: Optional[str]
    size_bytes: int
    sha256: str

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


def safe_display_name(name: Optional[str]) -> str:
    """Display-only version of the client filename (never used as a path)."""
    base = os.path.basename((name or "").replace("\\", "/")) or "upload"
    base = re.sub(r"[^\w.\- ()]+", "_", base, flags=re.UNICODE).strip(" .") or "upload"
    return base[:120]


async def save_upload(upload: UploadFile, *, upload_root: Path, max_bytes: int, suffix: str) -> StoredUpload:
    """Stream an upload into a fresh temporary directory under ``upload_root`` with a random
    filename, enforcing ``max_bytes`` while streaming (the body is never held in memory)."""
    upload_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="job_", dir=str(upload_root)))
    path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
    h = hashlib.sha256()
    size = 0
    try:
        with open(path, "wb") as fh:
            while True:
                chunk = await upload.read(CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise FileTooLargeError(
                        f"The file is larger than the {max_bytes / (1024 * 1024):.0f} MB limit.",
                        details={"max_bytes": max_bytes})
                h.update(chunk)
                fh.write(chunk)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        await upload.close()
    if size == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise InvalidInputError("The uploaded file is empty.")
    return StoredUpload(path=path, tmp_dir=tmp_dir, original_name=safe_display_name(upload.filename),
                        declared_mime=upload.content_type, size_bytes=size, sha256=h.hexdigest())


def sniff_video_container(path: Path) -> Optional[str]:
    """Identify common video containers from their magic bytes."""
    with open(path, "rb") as fh:
        head = fh.read(64)
    if len(head) < 12:
        return None
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        return "mov" if brand.startswith(b"qt") else "mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm" if b"webm" in head else "mkv"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
                                                 
    if head[4:8] in (b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"):
        return "mov"
    return None


VIDEO_MIME = {"mp4": "video/mp4", "mov": "video/quicktime", "webm": "video/webm",
              "mkv": "video/x-matroska", "avi": "video/x-msvideo"}


def require_extension(name: str, allowed: set, kind: str) -> str:
    ext = Path(name).suffix.lower()
    if ext and ext not in allowed:
        raise UnsupportedMediaError(
            f"Unsupported {kind} file extension '{ext}'. Supported: {', '.join(sorted(allowed))}.")
    return ext
