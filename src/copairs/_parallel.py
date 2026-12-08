"""CPU availability shared by copairs-managed thread pools."""

import os


def available_cpu_count() -> int:
    """Return usable CPUs, respecting process affinity when available.

    Affinity reflects taskset and scheduler/container cpusets, but not CPU
    bandwidth quotas. Callers can supply max_workers for those environments.
    Query on each call so changes to affinity take effect without a restart.
    """
    try:
        count = len(os.sched_getaffinity(0))
        if count > 0:
            return count
    except (AttributeError, OSError, NotImplementedError):
        pass

    # Python 3.13+ provides a portable process-level count. Earlier Python
    # versions (and unavailable process counts) fall back to the host count.
    for name in ("process_cpu_count", "cpu_count"):
        try:
            count = getattr(os, name)()
            if count is not None and count > 0:
                return count
        except (AttributeError, OSError, NotImplementedError):
            pass
    return 1
