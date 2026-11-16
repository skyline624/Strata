"""What the vendored placement code needs from the old memory manager (which is dropped: the brain schedules)."""

GIO = 1024**3


class MemoireInsuffisante(RuntimeError):
    """Even streamed from disk, the computation does not fit in the free VRAM."""
