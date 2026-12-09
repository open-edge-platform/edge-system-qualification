# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host-side RAM cap for benchmark containers.

``DockerClient.run_container`` has no memory-limit option, so the cap is applied with
``docker update`` once the container is running. A runaway pipeline is then OOM-killed
inside the container instead of the kernel killing host processes.
"""

import logging
import threading
import time
from contextlib import contextmanager
from typing import Optional

from esq.utils.media.memory_utils import get_container_memory_limit_bytes

logger = logging.getLogger(__name__)


@contextmanager
def cap_container_memory(docker_client, container_name: str, limit_bytes: Optional[int] = None, wait_s: float = 60.0):
    """
    Cap RAM (and disable swap) of ``container_name`` while the wrapped call runs.

    Use around a blocking ``docker_client.run_container(..., name=container_name)``. A
    background thread applies the limit as soon as the new container is running; if that
    fails the container simply runs uncapped.

    Args:
        docker_client: DockerClient instance.
        container_name: Name passed to ``run_container``.
        limit_bytes: Memory cap in bytes; defaults to total RAM minus a host reserve.
        wait_s: How long to wait for the container to start.
    """
    limit = limit_bytes or get_container_memory_limit_bytes()
    if not limit:
        yield
        return

    # run_container removes a same-named container first; never cap that one
    try:
        stale_id = docker_client.client.containers.get(container_name).id
    except Exception:
        stale_id = None

    stop = threading.Event()

    def _apply_limit():
        deadline = time.monotonic() + wait_s
        while not stop.is_set() and time.monotonic() < deadline:
            try:
                container = docker_client.client.containers.get(container_name)
                if container.id != stale_id and container.status == "running":
                    container.update(mem_limit=limit, memswap_limit=limit)
                    logger.info(f"Capped container '{container_name}' memory at {limit / 1024**3:.1f} GiB")
                    return
            except Exception:
                pass  # container not created yet
            stop.wait(0.2)
        if not stop.is_set():
            logger.warning(f"Could not apply memory cap to container '{container_name}'; running uncapped")

    thread = threading.Thread(target=_apply_limit, name=f"mem-cap-{container_name}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)
