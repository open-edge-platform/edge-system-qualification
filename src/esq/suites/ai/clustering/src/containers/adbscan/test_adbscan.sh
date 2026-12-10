#!/bin/bash

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# shellcheck disable=SC1090,SC1091 # Script path not available at static analysis time
source "/opt/ros/${ROS_DISTRO}/setup.bash"

# Prepare environment
cd "/opt/ros/${ROS_DISTRO}/benchmarking" || exit
UV_VERSION="0.13.13"
UV_INSTALLER_SHA256="6a1d7a83617dc91eaf8a991bc49a9995582d729805fb49eccc4706e9066c0f4d"
UV_INSTALLER="$(mktemp)"
curl -LsSf -o "${UV_INSTALLER}" "https://releases.astral.sh/github/uv/releases/download/${UV_VERSION}/uv-installer.sh" || exit 1
echo "${UV_INSTALLER_SHA256}  ${UV_INSTALLER}" | sha256sum -c - || exit 1
sh "${UV_INSTALLER}"
rm -f "${UV_INSTALLER}"
export PATH="$HOME/.local/bin:$PATH"

NO_PROMPT=1 make adbscan-benchmark

# Parse results
throughput=$(find monitoring_sessions/ -name kpi.json -print0 | xargs -0 cat | jq .throughput_hz | awk '{ sum+=$1; count++ } END { print sum/count }')
mean_latency=$(find monitoring_sessions/ -name kpi.json -print0 | xargs -0 cat | jq .mean_latency_ms | awk '{ sum+=$1; count++ } END { print sum/count }')
max_jitter=$(find monitoring_sessions/ -name kpi.json -print0 | xargs -0 cat | jq .max_jitter_ms | awk '{ sum+=$1; count++ } END { print sum/count }')
min_jitter=$(find monitoring_sessions/ -name kpi.json -print0 | xargs -0 cat | jq .min_jitter_ms | awk '{ sum+=$1; count++ } END { print sum/count }')
mean_jitter=$(find monitoring_sessions/ -name kpi.json -print0 | xargs -0 cat | jq .mean_jitter_ms | awk '{ sum+=$1; count++ } END { print sum/count }')
jitter_stdev=$(find monitoring_sessions/ -name kpi.json -print0 | xargs -0 cat | jq .jitter_stdev_ms | awk '{ sum+=$1; count++ } END { print sum/count }')
iterations=$(find monitoring_sessions/ -name kpi.json | wc -l)

mkdir -p "${HOME}/output"

# Write report
echo "{\"execution_results\": {\"throughput\": \"${throughput}\", \"mean_latency\": \"${mean_latency}\", \"max_jitter\": \"${max_jitter}\", \"min_jitter\": \"${min_jitter}\", \"mean_jitter\": \"${mean_jitter}\", \"jitter_stdev\": \"${jitter_stdev}\", \"iterations\": \"${iterations}\"}}" > "${HOME}/output/benchmark_report.json"

