# Chat Q&A Core

Runs the Chat Question-and-Answer Core sample application of Open Edge Platform* (RAG over a document corpus), ingests documents, sends questions, and measures streaming response latency.

| | |
|---|---|
| **Test suite** | `test_chatqna_core` (`src/esq/suites/ai/gen/test_chatqna_core.py`) |
| **Integration type** | [Type 2: reproduce the original flow](../../guides/developer/integration-types.md#type-2-reproduce-the-original-flow). It runs the application's own Docker* Compose stack and configuration from `open-edge-platform/edge-ai-libraries`, pinned to a commit. |
| **Key metric** | `p95_ttft_ms` (ms): 95th-percentile time to first streamed token |
| **Devices** | CPU and GPU, selected by `compute_device` (GPU assigns all models to the GPU in the model config) |

## How It Works

1. Download the application's Compose* file, NGINX template, and model configuration from `edge-ai-libraries` at `assets_repo_ref`, and bind every published port to `127.0.0.1`.
2. Start the Compose stack with the selected backend (`compose_profile`, `backend_service`) and wait until it is healthy.
3. Ingest the documents of `corpus_dir`, then send each prompt in `prompt_file` up to `prompt_limit`, repeating the prompt set for `iterations` iterations.
4. Report startup and ingestion time, the model ID, query success rate, p50/p95 query latency, p50/p95 TTFT, p50/p95 time to last streamed token (TTLT), and output tokens per second. A `scenario_matrix` entry runs several backends in one test case and reports them together.

## Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| `p50_ttft_ms` | ms | 50th-percentile time to first streamed token |
| `p95_ttft_ms` | ms | 95th-percentile time to first streamed token; key metric |
| `p50_ttl_latency_ms` | ms | 50th-percentile time to last streamed token |
| `p95_ttl_latency_ms` | ms | 95th-percentile time to last streamed token |
| `output_tokens_per_second` | tokens/sec | Generated output throughput |
| `query_success_rate` | ratio | Fraction of queries that completed successfully |
| `model_id` | text | Model identifier read from the model configuration |

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `assets_repo_ref` | `main` | `edge-ai-libraries` commit of the downloaded application files. The profile pins the commit of the `2026.3` tag. |
| `backend_runtime`, `compute_device` | `openvino`, `cpu` | Model backend (`openvino` or `ollama`) and device |
| `compose_profile`, `backend_service` | `OPENVINO`, `chatqna-core-openvino` | Compose profile and backend service to start |
| `backend_tag`, `ui_tag`, `registry` | `core_2026.3.0`, `core_2026.3.0`, `intel/` | Application image tags and registry |
| `include_ui`, `pull_images` | `false`, `true` | Start the UI service, pull images before starting |
| `compose_file`, `model_config_path`, `corpus_dir`, `prompt_file` | downloaded defaults | Override the application files, documents, and prompts. Unset uses the upstream sizing-tool document and prompt; `GEN-CHAT-004` sets five document-agnostic prompts. |
| `prompt_limit`, `iterations`, `warmup_query`, `keep_documents_after_run` | `5`, `5`, unset, `false` | Maximum prompt count, repeated prompt-set iterations, optional warm-up question, keep ingested documents |
| `model_id` | read from `model_config_path` | Model identifier reported with each scenario |
| `scenario_matrix` | `[]` | Several backend scenarios, each with its own `test_id` and overrides, run in one test case |
| `startup_timeout_seconds`, `startup_attempts`, `startup_poll_interval_seconds` | `2700`, `2`, `15` | Waiting for the stack to become healthy |
| `startup_log_timeout_seconds` | the smaller of `600` and `startup_timeout_seconds` | Seconds to wait for the startup log messages |
| `health_url`, `api_base_url` | `http://127.0.0.1:8888/health`, `http://127.0.0.1:8888` | Health check endpoint and base URL of the application API |
| `request_timeout_seconds`, `timeout` | `180`, `1800` | Per-request and per-test time limits in seconds |
| `ref_p50_query_latency_ms`, `ref_p95_query_latency_ms`, `ref_ttft_ms` | `-1.0` | Reference values shown with the results (`-1` means none) |
| `preserve_environment`, `compose_project_name` | `false`, `esq-chatqna-core` | Keep the stack after the test, compose project name |

## Profiles

<!-- esq:suite-profiles test_chatqna_core -->

## Run

```bash
esq run --profile profile.horizontal.ai.gen-chatqna-core --filter test_id=GEN-CHAT-001
```
