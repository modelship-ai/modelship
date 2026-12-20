"""Reading a form request's uploaded files before it crosses the Ray boundary, which an ``UploadFile`` can't."""

from __future__ import annotations

from typing import Any

from fastapi import UploadFile
from pydantic import BaseModel


async def read_uploads[R: BaseModel](request: R, *fields: str, **replace: Any) -> tuple[list[bytes | None], R]:
    """The bytes of each upload *fields* names, None for one that wasn't sent, every file closed after; and *request*
    rebuilt without those fields, with *replace* set."""
    uploads: list[UploadFile | None] = [getattr(request, name) for name in fields]
    try:
        data = [await upload.read() if upload is not None else None for upload in uploads]
    finally:
        for upload in uploads:
            if upload is not None:
                await upload.close()
    fields_left = {**request.model_dump(exclude=set(fields)), **replace}
    return data, type(request).model_construct(**fields_left)


__all__ = ["read_uploads"]
