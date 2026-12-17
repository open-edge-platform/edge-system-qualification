# Wind Turbine Time-Series

Runs the Wind Turbine Anomaly Detection sample application of Open Edge Platform, streams simulated sensor data into it over OPC UA* or MQTT, and measures how many data points it processes and the end-to-end latency.

| | |
|---|---|
| **Test suite** | `test_wind_turbine` (`src/esq/suites/ai/timeseries/test_wind_turbine.py`) |
| **Integration type** | [Type 2: reproduce the original flow](../../guides/developer/integration-types.md#type-2-reproduce-the-original-flow). It runs the application's own Docker* Compose stack and configuration from `open-edge-platform/manufacturing-ai-suite`, pinned to a commit. |
| **Key metric** | `throughput` (data points/s, higher is better), with `latency` (s) |
| **Devices** | CPU or GPU for the analytics (`compute_device`) |

## How It Works

1. Download the application's compose file and configuration from `manufacturing-ai-suite` at `assets_repo_ref`.
2. Start the stack with `num_streams` simulated data streams over `ingestion_mode` (`opcua` or `mqtt`).
3. Wait until the services are ready, then read the processed points and their timestamps from InfluxDB*.
4. Report throughput and latency. A `scenario_matrix` entry runs several stream, ingestion, and device combinations in one test case.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `assets_repo_ref` | `main` | `manufacturing-ai-suite` commit of the downloaded application files. The profile pins the commit of the `2026.3` tag. |
| `ingestion_mode` | `opcua` | Data ingestion: `opcua` or `mqtt` |
| `compute_device` | `unknown` | Analytics device, `cpu` or `gpu` |
| `num_streams`, `num_data_points` | `1`, `1000` | Simulated streams and data points per stream |
| `ingestion_interval`, `continuous_simulator_ingestion` | `1s`, `true` | Simulator pacing |
| `scenario_matrix` | `[]` | Several scenarios, each with its own `test_id` and overrides, run in one test case |
| `image_suffix` | `2026.3.0` | Application image tag |
| `docker_registry` | unset | Registry prefix for the application images, as `host[:port][/path]`. The host must be on the [registry allow-list](#docker-registry-allow-list), otherwise the test fails. Unset pulls from Docker Hub. |
| `mqtt_publisher_sampling_rate`, `mqtt_publisher_streams_per_container`, `mqtt_scale_publishers`, `scale_stream_containers` | `10`, `1`, `true`, `true` | How simulated streams are spread over containers |
| `influx_*` | see code | Where and how throughput and latency are read from InfluxDB, for example `influx_min_collection_seconds` (`60`) and `influx_poll_timeout_seconds` (`180`) |
| `services_ready_timeout_seconds`, `timeout` | `300`, `1200` | Time limits in seconds |
| `ref_throughput`, `ref_latency`, `throughput_percent_delta_threshold` | unset, unset, `5.0` | Reference values. When `ref_throughput` is set, the measured throughput may be at most this many percent below it. |
| `debug_preserve_environment` | `false` | Keep the stack after the test |
| `enforce_ingestion_mode_services` | `true` | Start only the services of the `ingestion_mode`: the OPC UA server for `opcua`, the MQTT publisher for `mqtt`. `false` starts all requested services. |
| `metric_source` | `influx` | `influx` reads throughput and latency from InfluxDB. Any other value reports `ref_throughput` and `ref_latency` unchanged. |

### Docker Registry Allow-List

A `docker_registry` override is accepted only if its host is on the allow-list. The default list is `docker.io`, `registry-1.docker.io`, `ghcr.io`, `quay.io`, `gcr.io`, and `mcr.microsoft.com`. To permit another registry, such as a private mirror, list it in the `CORE_ALLOWED_DOCKER_REGISTRIES` environment variable (comma-separated hosts, with an optional port):

```bash
CORE_ALLOWED_DOCKER_REGISTRIES=registry.internal:5000 esq run --profile profile.vertical.manufacturing.timeseries-wt --filter test_id=MFG-WTC-001
```

A rejected value fails the test with `Docker registry '<host>' is not on the allow-list`. The value must also be a lowercase `host[:port][/path]` without `.` or `..` path segments.

## Profiles

<!-- esq:suite-profiles test_wind_turbine -->

## Run

```bash
esq run --profile profile.vertical.manufacturing.timeseries-wt --filter test_id=MFG-WTC-001
```
