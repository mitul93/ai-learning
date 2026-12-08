import math
import os
from pathlib import Path


def available_cpus() -> int:
    n = len(os.sched_getaffinity(0))  # cpuset-aware

    # cgroup v2
    p = Path("/sys/fs/cgroup/cpu.max")
    if p.exists():
        quota, period = p.read_text().split()
        if quota != "max":
            return max(1, min(n, math.ceil(int(quota) / int(period))))
        return n

    # cgroup v1
    q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    per = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q.exists() and per.exists():
        quota, period = int(q.read_text()), int(per.read_text())
        if quota > 0:
            return max(1, min(n, math.ceil(quota / period)))
    return n
