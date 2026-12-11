# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read supplemental GPU memory utilization through the xpu-smi CLI."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess  # nosec B404 # Fixed xpu-smi arguments; no shell or user input.

logger = logging.getLogger(__name__)

_TIMEOUT_S = 10
_MEMORY_UTILIZATION_METRIC = "5"  # xpu-smi dump metric id: GPU Memory Utilization (%)


class XpuSmiUtils:
    """Unprivileged wrapper for the single xpu-smi metric ESQ supplements."""

    _failure_logged = False
    # Devices xpu-smi can read (id -> BDF), decided once by the first check; None until then.
    _bdf_cache: dict[str, str] | None = None

    @staticmethod
    def _run(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(  # nosec B603 # Fixed executable and arguments; shell=False.
                ["xpu-smi", *args],
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            XpuSmiUtils._log_failure("Unable to run xpu-smi %s: %s", args[0], exc)
            return None

        if proc.returncode != 0:
            XpuSmiUtils._log_failure("xpu-smi %s failed: %s", args[0], proc.stderr.strip())
            return None
        return proc.stdout

    @staticmethod
    def _log_failure(message: str, *args: object) -> None:
        # Sampled every interval; warn once, then keep the log quiet.
        if XpuSmiUtils._failure_logged:
            logger.debug(message, *args)
        else:
            XpuSmiUtils._failure_logged = True
            logger.warning(message, *args)

    @staticmethod
    def _readable_devices() -> dict[str, str]:
        """Run once: keep devices that discovery reports as normal and that answer one dump."""
        output = XpuSmiUtils._run(["discovery", "-j"])
        if not output:
            return {}
        try:
            devices = json.loads(output).get("device_list", [])
        except (ValueError, AttributeError):
            XpuSmiUtils._log_failure("xpu-smi discovery returned unparseable output")
            return {}

        readable: dict[str, str] = {}
        for device in devices:
            if "device_id" not in device or not device.get("pci_bdf_address"):
                continue
            device_id, bdf = str(device["device_id"]), str(device["pci_bdf_address"]).lower()
            state = str(device.get("device_state") or "normal")
            if state.strip().lower() != "normal":
                logger.warning(
                    "xpu-smi reports device %s (%s) as '%s'; GPU memory utilization is unavailable "
                    "(see docs/guides/troubleshooting.md).",
                    device_id,
                    bdf,
                    state,
                )
            elif XpuSmiUtils._memory_util(device_id) is None:
                logger.warning(
                    "xpu-smi cannot read device %s (%s); GPU memory utilization is unavailable.", device_id, bdf
                )
            else:
                readable[device_id] = bdf
        return readable

    @staticmethod
    def _memory_util(device_id: str) -> float | None:
        # Per-device query with long options: "-d -1" is parsed as a flag by some xpu-smi builds.
        output = XpuSmiUtils._run(
            ["dump", "--device", device_id, "--metrics", _MEMORY_UTILIZATION_METRIC, "--number", "1"]
        )
        if output is None:
            return None
        # Rows are comma- or whitespace-separated: "<timestamp> <DeviceId> <memory utilization>".
        # The header row has no known device id.
        for line in output.splitlines():
            columns = [column for column in re.split(r"[,\s]+", line.strip()) if column]
            if len(columns) < 3 or columns[1] != device_id:
                continue
            value = XpuSmiUtils._parse_numeric(columns[-1])
            if value is not None:
                return max(0.0, min(100.0, value))
        return None

    @staticmethod
    def memory_util_map() -> dict[str, float]:
        if shutil.which("xpu-smi") is None:
            return {}

        if XpuSmiUtils._bdf_cache is None:
            XpuSmiUtils._bdf_cache = XpuSmiUtils._readable_devices()

        memory_util: dict[str, float] = {}
        for device_id, bdf in XpuSmiUtils._bdf_cache.items():
            value = XpuSmiUtils._memory_util(device_id)
            if value is not None:
                memory_util[bdf] = value
        return memory_util

    @staticmethod
    def _parse_numeric(cell: str) -> float | None:
        if not cell or cell.upper() == "N/A":
            return None
        match = re.search(r"[-+]?\d*\.?\d+", cell)
        if not match:
            return None
        try:
            return float(match.group(0))
        except ValueError:
            return None
