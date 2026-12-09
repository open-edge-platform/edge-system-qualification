# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Process liveness helpers shared across ESQ suites."""

import os
from typing import Optional


def get_process_start_time(pid: int) -> Optional[int]:
    """Return the process start time (clock ticks since boot) from ``/proc``, or None if unavailable."""
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as stat_file:
            stat = stat_file.read()
        # The command name (field 2) can contain spaces and parentheses, so split after the last ")".
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def is_process_running(pid: int, start_time: Optional[int] = None) -> bool:
    """
    Return True if a process with ``pid`` is alive.

    Args:
        pid: Process id to check.
        start_time: Start time recorded with :func:`get_process_start_time`. When given, the
            process only counts as running if its start time still matches, so a recycled
            pid owned by an unrelated process is not mistaken for the original one.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # Exists but owned by another user.
    except OSError:
        return False

    if start_time is None:
        return True
    return get_process_start_time(pid) == start_time
