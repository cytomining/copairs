"""CPU availability shared by copairs-managed thread pools."""

import os


def available_cpu_count() -> int:
    """Respect affinity and Python CPU-count caps, falling back to one."""
    counts = []
    for probe in (
        lambda: len(os.sched_getaffinity(0)),
        lambda: os.process_cpu_count(),
        os.cpu_count,
    ):
        try:
            count = probe()
            if count is not None and count > 0:
                counts.append(count)
        except (AttributeError, OSError, NotImplementedError):
            pass
    return min(counts, default=1)
