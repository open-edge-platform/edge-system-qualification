# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Allow-list validation for Docker registry overrides."""

import os
import re

ALLOWED_REGISTRIES_ENV = "CORE_ALLOWED_DOCKER_REGISTRIES"

# Public registries accepted by default; operators extend the list through ALLOWED_REGISTRIES_ENV.
DEFAULT_ALLOWED_REGISTRIES = frozenset(
    {
        "docker.io",
        "registry-1.docker.io",
        "ghcr.io",
        "quay.io",
        "gcr.io",
        "mcr.microsoft.com",
    }
)

_REGISTRY_RE = re.compile(r"^([a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?)(:[0-9]{1,5})?(/[a-z0-9._-]+)*/?$")


def allowed_registries() -> set[str]:
    """Return the default allow-list plus hosts listed in the environment (comma-separated)."""
    extra = {item.strip().lower() for item in os.environ.get(ALLOWED_REGISTRIES_ENV, "").split(",") if item.strip()}
    return set(DEFAULT_ALLOWED_REGISTRIES) | extra


def validate_docker_registry(registry: str | None) -> str:
    """Return a normalized registry prefix ending in ``/`` (or ``""``), or raise ValueError.

    The host (with optional port) must be on the allow-list; the path must be a plain
    lowercase repository prefix.
    """
    value = (registry or "").strip().lower()
    if not value:
        return ""
    if not _REGISTRY_RE.fullmatch(value):
        raise ValueError(f"Invalid Docker registry '{registry}': expected host[:port][/path]")
    host = value.split("/", 1)[0]
    if any(segment in (".", "..") for segment in value.split("/")[1:]):
        raise ValueError(f"Invalid Docker registry '{registry}': path segments '.' and '..' are not allowed")
    if host not in allowed_registries():
        raise ValueError(
            f"Docker registry '{host}' is not on the allow-list; "
            f"set {ALLOWED_REGISTRIES_ENV} to a comma-separated list of trusted registries to permit it"
        )
    return value if value.endswith("/") else f"{value}/"
