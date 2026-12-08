"""CPU availability shared by copairs-managed thread pools."""

import os


def available_cpu_count() -> int:
    """Query affinity, process count (Python 3.13+), then host count."""
    for probe in (
        lambda: len(os.sched_getaffinity(0)),
        lambda: os.process_cpu_count(),
        os.cpu_count,
    ):
        try:
            count = probe()
            if count is not None and count > 0:
                return count
        except (AttributeError, OSError, NotImplementedError):
            pass
    return 1
