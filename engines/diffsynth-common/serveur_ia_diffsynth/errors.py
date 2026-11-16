"""gRPC status of a failure inside a generation (shared by every engine service)."""

from __future__ import annotations

import grpc


def status_for(error: BaseException) -> tuple[grpc.StatusCode, str]:
    name = type(error).__name__
    if name == "OutOfMemoryError" or isinstance(error, MemoryError):
        return grpc.StatusCode.RESOURCE_EXHAUSTED, f"GPU out of memory: lower the resolution or the size of the request ({error})"
    if isinstance(error, ValueError):
        return grpc.StatusCode.INVALID_ARGUMENT, str(error)
    if isinstance(error, FileNotFoundError):
        return grpc.StatusCode.FAILED_PRECONDITION, str(error)
    return grpc.StatusCode.INTERNAL, f"{name}: {error}"
