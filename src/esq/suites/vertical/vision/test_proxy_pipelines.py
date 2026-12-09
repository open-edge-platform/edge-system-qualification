# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import grp
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Optional

import allure
import pandas as pd
import pytest
from esq.utils.genutils import plot_grouped_bar_chart
from esq.utils.media import (
    detect_display_settings,
    determine_display_output,
    get_x11_environment,
    get_x11_volumes,
)
from esq.utils.media.container_memory import cap_container_memory
from esq.utils.media.validation import detect_platform_type, get_unsupported_metro_dgpu_ids
from sysagent.utils.config import ensure_dir_permissions
from sysagent.utils.core import Metrics, Result
from sysagent.utils.infrastructure import DockerClient
from sysagent.utils.system.ov_helper import get_available_devices_by_category

# Use FW API for secure subprocess execution
try:
    from sysagent.utils.core.process import ProcessSecurityConfig, get_executor
except ModuleNotFoundError:
    # Fallback for container environments (should not happen in test suite)
    ProcessSecurityConfig = None
    get_executor = None

logger = logging.getLogger(__name__)

test_container_path = "src/containers/proxy_pipeline_benchmark/"


def _normalize_device_categories(device_value, default: str = "igpu") -> list[str]:
    if isinstance(device_value, str):
        categories = [device_value]
    elif isinstance(device_value, (list, tuple, set)):
        categories = [str(category) for category in device_value]
    elif device_value is None:
        categories = [default]
    else:
        categories = [str(device_value)]

    normalized = [category.strip().lower() for category in categories if str(category).strip()]
    return normalized if normalized else [default]


def _skip_unsupported_metro_dgpu(device_categories: list[str]) -> None:
    unsupported_ids = sorted(get_unsupported_metro_dgpu_ids(device_categories))
    if unsupported_ids:
        pytest.skip(
            "Metro/dependent dGPU test is not supported on device ID(s): "
            f"{', '.join(unsupported_ids)}"
        )


def _resolve_esq_build_context(test_file_dir: Path, relative_dockerfile: str) -> Path:
    candidate_paths = [
        test_file_dir.parents[2],
        Path.cwd() / "src" / "esq",
        Path.cwd() / "esq",
    ]

    for candidate in candidate_paths:
        dockerfile_path = candidate / relative_dockerfile
        if candidate.is_dir() and dockerfile_path.is_file():
            return candidate

    raise FileNotFoundError(
        f"Unable to resolve Docker build context for '{relative_dockerfile}'. "
        f"Checked: {[str(path) for path in candidate_paths]}"
    )

def _verify_proxy_image_x11_tools(docker_client: DockerClient, image_tag: str) -> None:
    """Verify proxy image contains required X11 tools used by runtime display probes."""
    probe_cmd = "command -v xdpyinfo && command -v xauth"
    probe_container_name = f"proxy_x11_probe_{os.getpid()}_{int(time.time())}"
    logger.info(f"Verifying X11 tools in proxy image '{image_tag}'")

    try:
        result = docker_client.run_container(
            name=probe_container_name,
            image=image_tag,
            entrypoint=["/bin/sh", "-lc"],
            command=probe_cmd,
            detach=True,
            remove=False,
            mode="batch",
            attach_logs=True,
            timeout=30,
        )
        probe_output = (result or {}).get("container_logs_text", "").strip()
        logger.info(f"X11 tool probe succeeded for '{image_tag}'. Output: {probe_output}")
    except Exception as probe_error:
        raise RuntimeError(
            f"Proxy image '{image_tag}' is missing required X11 tools (xdpyinfo/xauth), "
            f"or image probe failed: {probe_error}"
        ) from probe_error
    finally:
        try:
            docker_client.cleanup_container(probe_container_name, timeout=10)
        except Exception as cleanup_error:
            logger.debug(f"Probe cleanup warning for {probe_container_name}: {cleanup_error}")

def _create_proxy_pipeline_metrics(suite_name: str, value: str = "N/A", unit: Optional[str] = None) -> dict:
    """
    Create proxy pipeline performance metrics dictionary based on suite type.

    Args:
        suite_name: Suite name - "SmartAIRunner", "VisualAIRunner", "VsaasAIRunner", or "LPRAIRunner"
        value: Initial value for all metrics (default: "N/A")
        unit: Unit for metrics (default: None for N/A values)

    Returns:
        Dictionary of Metrics objects for the specified suite
    """
    # Common metrics for all suites (based on CSV columns available from container)
    # Note: CPU/Memory metrics excluded - not provided by container CSV output
    base_metrics = {
        "max_streams": Metrics(unit=unit, value=value, is_key_metric=True),
        "avg_fps": Metrics(unit=unit, value=value, is_key_metric=False),
        "gpu_freq_mhz": Metrics(unit=unit, value=value, is_key_metric=False),
        "pkg_power_w": Metrics(unit=unit, value=value, is_key_metric=False),
        "duration_s": Metrics(unit=unit, value=value, is_key_metric=False),
    }

    return base_metrics


def folder_copy_all(src_dir, dst_dir):
    # Ensure destination exists
    os.makedirs(dst_dir, exist_ok=True)

    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)

        if os.path.isdir(src_path):
            # Recursively copy directories
            shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
        else:
            # Copy individual files
            shutil.copy2(src_path, dst_path)  # preserves metadata


def proxy_pl_suite(suite_name: str, resources_base_dir: str):
    """
    Configure test suite and CSV files based on suite name.

    Args:
        suite_name: Name of the suite to run
        resources_base_dir: Base directory for downloading resources (under esq_data)

    Returns:
        tuple: (test_suite_name, list of expected CSV files, models_path, videos_path)
    """
    csvlist = []

    if suite_name in ("SmartAIRunner", "VisualAIRunner", "VsaasAIRunner"):
        # Common resource preparation for Smart NVR, Headed Visual AI, and VSaaS
        # Resources stored under esq_data/data/vertical/vision/results/ppl/resources
        models_path = os.path.join(resources_base_dir, "models")
        video_path = os.path.join(resources_base_dir, "videos")
        os.makedirs(models_path, exist_ok=True)
        ensure_dir_permissions(models_path, uid=os.getuid(), gid=os.getgid(), mode=0o775)
        os.makedirs(video_path, exist_ok=True)
        ensure_dir_permissions(video_path, uid=os.getuid(), gid=os.getgid(), mode=0o775)

        # Download proxy pipeline models and videos using Python utility
        logger.info("Downloading proxy pipeline resources (models and videos)...")
        try:
            from esq.utils.models.proxy_pipeline_resources import download_proxy_pipeline_resources

            success = download_proxy_pipeline_resources(models_path, video_path)
            if not success:
                raise RuntimeError("Failed to download proxy pipeline resources")

            logger.info(f"Proxy pipeline resources prepared: models={models_path}, videos={video_path}")

        except ImportError as e:
            logger.error(f"Failed to import proxy pipeline resource downloader: {e}")
            raise RuntimeError(f"Proxy pipeline resource downloader not available: {e}") from e
        except Exception as e:
            logger.error(f"Failed to download proxy pipeline resources: {e}")
            raise RuntimeError(f"Proxy pipeline resource download failed: {e}") from e

        # Set test suite name based on suite_name
        if suite_name == "SmartAIRunner":
            test_suite = "smart_nvr_benchmark"
            csvlist.append("smart_nvr_proxy_pipeline.csv")
        elif suite_name == "VisualAIRunner":
            test_suite = "headed_visual_ai_benchmark"
            csvlist.append("headed_visual_ai_proxy_pipeline.csv")
        else:  # VsaasAIRunner
            test_suite = "ai_vsaas_benchmark"
            csvlist.append("ai_vsaas_proxy_pipeline.csv")

    elif suite_name == "LPRAIRunner":
        test_suite = "lpr_benchmark"
        # LPR resources stored under esq_data/data/vertical/vision/results/ppl/resources
        models_path = os.path.join(resources_base_dir, "models")
        video_path = os.path.join(resources_base_dir, "videos")
        os.makedirs(models_path, exist_ok=True)
        ensure_dir_permissions(models_path, uid=os.getuid(), gid=os.getgid(), mode=0o775)
        os.makedirs(video_path, exist_ok=True)
        ensure_dir_permissions(video_path, uid=os.getuid(), gid=os.getgid(), mode=0o775)

        # Download LPR models and videos using Python utility
        logger.info("Downloading LPR resources (models and videos)...")
        try:
            from esq.utils.models.lpr_resources import download_lpr_resources

            success = download_lpr_resources(models_path, video_path)
            if not success:
                raise RuntimeError("Failed to download LPR resources")

            logger.info(f"LPR resources prepared: models={models_path}, videos={video_path}")

        except ImportError as e:
            logger.error(f"Failed to import LPR resource downloader: {e}")
            raise RuntimeError(f"LPR resource downloader not available: {e}") from e
        except Exception as e:
            logger.error(f"Failed to download LPR resources: {e}")
            raise RuntimeError(f"LPR resource download failed: {e}") from e
        csvlist.append("lpr_proxy_pipeline.csv")

    else:
        test_suite = "None"
        models_path = None
        video_path = None

    return test_suite, csvlist, models_path, video_path


def _generate_proxy_pipeline_charts(pp_results: str, suite_name: str, configs: dict, logger):
    """
    Generate performance charts for proxy pipeline benchmarks.

    Creates charts showing AI Channels/Streams vs Device/Mode, grouped by Model/Configuration.
    Chart layout varies by suite type:
    - Smart NVR, Headed Visual, VSaaS: AI Channels (y) vs Devices (x), grouped by Models
    - LPR: AI Channels (y) vs Modes (x), no grouping or grouped by configuration

    Args:
        pp_results: Path to directory containing CSV result files
        suite_name: Suite name (SmartAIRunner, VisualAIRunner, VsaasAIRunner, LPRAIRunner)
        configs: Test configuration dictionary containing metadata
        logger: Logger instance for debug/error messages
    """
    try:
        # Map suite names to CSV files and chart configurations
        suite_config = {
            "SmartAIRunner": {
                "csv_file": "smart_nvr_proxy_pipeline.csv",
                "chart_title": "Smart NVR - AI Channels Performance",
                "x_column": "Device",
                "y_column": "AI Channels",
                "group_column": "Model",
                "xlabel": "Device",
                "ylabel": "AI Channels (Stream Count)",
            },
            "VisualAIRunner": {
                "csv_file": "headed_visual_ai_proxy_pipeline.csv",
                "chart_title": "Headed Visual AI - AI Channels Performance",
                "x_column": "Device",
                "y_column": "AI Channels",
                "group_column": "Model",
                "xlabel": "Device",
                "ylabel": "AI Channels (Stream Count)",
            },
            "VsaasAIRunner": {
                "csv_file": "ai_vsaas_proxy_pipeline.csv",
                "chart_title": "VSaaS AI - AI Channels Performance",
                "x_column": "Device",
                "y_column": "AI Channels",
                "group_column": "Model",
                "xlabel": "Device",
                "ylabel": "AI Channels (Stream Count)",
            },
            "LPRAIRunner": {
                "csv_file": "lpr_proxy_pipeline.csv",
                "chart_title": "LPR Pipeline - AI Channels Performance",
                "x_column": "Mode",
                "y_column": "Streams",
                "group_column": "Mode",  # Same as x_column for no grouping
                "xlabel": "Mode",
                "ylabel": "AI Channels (Stream Count)",
            },
        }

        # Get configuration for this suite
        config = suite_config.get(suite_name)
        if not config:
            logger.warning(f"No chart configuration found for suite: {suite_name}")
            return

        csv_path = Path(f"{pp_results}/{config['csv_file']}")
        if not csv_path.exists():
            logger.debug(f"CSV file not found for {suite_name}: {csv_path}")
            return

        try:
            # Read CSV data
            df = pd.read_csv(csv_path)
            df = df.fillna(0.0)

            # Normalize column names
            df.columns = [col.strip() for col in df.columns]

            # Normalize string data in Model column (strip leading/trailing spaces)
            if "Model" in df.columns:
                df["Model"] = df["Model"].astype(str).str.strip()

            # Check if required columns exist
            required_cols = [config["x_column"], config["y_column"]]
            if config["x_column"] != config["group_column"]:
                required_cols.append(config["group_column"])

            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                logger.warning(f"Missing columns in {suite_name} CSV: {missing_cols}")
                logger.debug(f"Available columns: {list(df.columns)}")
                return

            # Extract reference values - model-specific for all tests
            reference_value = None
            reference_platform = "Reference Platform"

            # For LPR, extract mode-specific reference values from CSV
            # Note: Column names are "Ref FPS" and "Ref Platform" after normalization
            if suite_name == "LPRAIRunner" and "Mode" in df.columns and "Ref FPS" in df.columns:
                # Build dict of mode -> reference value
                reference_value = {}
                for _, row in df.iterrows():
                    mode = row.get("Mode")
                    ref_fps = row.get("Ref FPS")
                    if mode and ref_fps and pd.notna(ref_fps):
                        # Use Mode as key (matches x_column for LPR)
                        reference_value[mode] = float(ref_fps)

                # Get reference platform from first row
                if "Ref Platform" in df.columns:
                    ref_platform_val = df["Ref Platform"].iloc[0]
                    if pd.notna(ref_platform_val):
                        reference_platform = str(ref_platform_val)

                logger.info(f"Extracted mode-specific reference values for {suite_name}: {reference_value}")
            else:
                # Smart NVR, Headed Visual AI, VSaaS: model-specific references
                # Actual CSV has "Ref AI Channels" and "Ref Platform" (not "Reference FPS"/"Reference Platform")
                if "Model" in df.columns and "Ref AI Channels" in df.columns:
                    model_reference_map = {}
                    reference_platforms = set()

                    # Extract reference value for each unique model from "Ref AI Channels" column
                    for model in df["Model"].unique():
                        model_df = df[df["Model"] == model]
                        if not model_df.empty:
                            # Ref AI Channels column contains AI Channel count reference values
                            ref_value = model_df.iloc[0].get("Ref AI Channels")
                            ref_platform = model_df.iloc[0].get("Ref Platform", "")

                            if not pd.isna(ref_value) and ref_value > 0:
                                model_reference_map[model] = float(ref_value)
                                if ref_platform:
                                    reference_platforms.add(ref_platform)

                    if model_reference_map:
                        reference_value = model_reference_map
                        # Use combined platform list if multiple platforms exist
                        reference_platform = ", ".join(sorted(reference_platforms))
                        logger.info(f"Model-specific reference values (AI Channels): {model_reference_map}")
                    else:
                        logger.warning(f"No model-specific reference values found in CSV for {suite_name}")
                else:
                    logger.warning(f"Required columns (Model, Ref AI Channels) not found in CSV for {suite_name}")

            # Create chart output path
            chart_filename = f"chart_{suite_name.lower()}.png"
            chart_path = csv_path.parent / chart_filename

            # Color map for models/devices
            color_map = {
                # Models
                "yolov5s": "#1f77b4",  # Blue
                "yolov8n": "#ff7f0e",  # Orange
                "efficientdet": "#2ca02c",  # Green
                "ssd": "#d62728",  # Red
                "mobilenet": "#9467bd",  # Purple
                "resnet": "#8c564b",  # Brown
                # Devices
                "iGPU": "#1f77b4",  # Blue
                "dGPU": "#ff7f0e",  # Orange
                "CPU": "#2ca02c",  # Green
                # Modes
                "Standard": "#1f77b4",  # Blue
                "Optimized": "#ff7f0e",  # Orange
                "High-Throughput": "#2ca02c",  # Green
            }

            # Generate grouped bar chart
            # For dict reference_value (mode-specific), adjust label
            if isinstance(reference_value, dict):
                ref_label = f"Reference ({reference_platform})"
            else:
                ref_label = f"Reference ({reference_platform})" if reference_value else "Reference"

            plot_grouped_bar_chart(
                csv_path=csv_path,
                output_path=chart_path,
                x_column=config["x_column"],
                y_column=config["y_column"],
                group_column=config["group_column"],
                title=config["chart_title"],
                xlabel=config["xlabel"],
                ylabel=config["ylabel"],
                reference_value=reference_value,
                reference_label=ref_label,
                figsize=(12, 6),
                rotation=0,
                color_map=color_map,
            )

            # Attach chart to Allure report
            if chart_path.exists():
                with open(chart_path, "rb") as f:
                    allure.attach(
                        f.read(),
                        name=f"Performance Chart - {suite_name}",
                        attachment_type=allure.attachment_type.PNG,
                    )
                logger.info(f"Generated and attached chart: {chart_filename}")

                # Clean up chart file
                chart_path.unlink()
            else:
                logger.error(f"Chart file was not created at: {chart_path}")
                logger.error("Chart generation may have failed - check logs above")

        except Exception as csv_error:
            logger.error(f"Failed to generate chart for {suite_name}: {csv_error}", exc_info=True)
            logger.error(f"CSV path: {csv_path}, Chart path: {chart_path if 'chart_path' in locals() else 'undefined'}")

    except Exception as chart_error:
        logger.warning(f"Failed to generate proxy pipeline charts: {chart_error}", exc_info=True)


def _initialize_csv_files(output_dir: str, csv_files: list):
    """
    Initialize CSV files with proper headers for proxy pipeline benchmarks.

    The container's update_csv function expects CSV files to exist with headers
    before it can write results (opens with "r+" mode).

    Args:
        output_dir: Output directory where CSV files will be created
        csv_files: List of CSV filenames to initialize
    """
    # CSV header formats for different proxy pipeline benchmarks
    csv_headers = {
        "lpr_proxy_pipeline.csv": (
            "Pipeline, Model, Mode, Devices, Streams, Average FPS,"
            "GPU Freq, Pkg Power,"
            "Ref Platform, Ref FPS, Ref GPU Freq, Ref Pkg Power,"
            "Duration(s), Errors"
        ),
        "headed_visual_ai_proxy_pipeline.csv": (
            "Pipeline, Device, Codec, Resolution, Model, Num Monitors, AI Channels,"
            "GPU Freq, Pkg Power,"
            "Ref Platform, Ref AI Channels, Ref GPU Freq, Ref Pkt Power,"
            "Duration(s), Errors"
        ),
        "ai_vsaas_proxy_pipeline.csv": (
            "Pipeline, Device, Codec, Resolution, Model, AI Channels,"
            "GPU Freq, Pkg Power,"
            "Ref Platform, Ref AI Channels, Ref GPU Freq, Ref Pkt Power,"
            "Duration(s), Errors"
        ),
        "smart_nvr_proxy_pipeline.csv": (
            "Pipeline, Device, Codec, Resolution, Model, Compose, Num Monitors, Non-AI Channels, AI Channels,"
            "GPU Freq, Pkg Power,"
            "Ref Platform, Ref AI Channels, Ref GPU Freq, Ref Pkt Power,"
            "Duration(s), Errors"
        ),
        "default": (
            "Pipeline,Device Used,Input Codec,Input Resolution,Input Channels,"
            "Model,Compose,Number of Monitors,AI Channels,Average FPS,"
            "Reference Platform,Reference FPS,"
            "CPU Avg,CPU Peak,Mem Avg,Mem Peak,GPU Util Avg,GPU Util Peak,GPU Mem Avg,GPU Mem Peak,"
            "Duration(s),Errors"
        ),
    }

    for csv_file in csv_files:
        csv_path = Path(output_dir) / csv_file
        if not csv_path.exists():
            # Get appropriate header: LPR-specific or default for all others
            csv_header = csv_headers.get(csv_file, csv_headers["default"])
            logger.info(f"Initializing CSV file: {csv_file}")
            csv_path.write_text(f"{csv_header}\n")
            # Ensure proper permissions for container to write (owner/group rw, no world access)
            os.chmod(csv_path, 0o660)
        else:
            logger.debug(f"CSV file already exists: {csv_file}")


def _run_proxy_pipeline_container(
    docker_client: DockerClient,
    container_name: str,
    image_name: str,
    image_tag: str,
    benchmark_script: str,
    output_dir: str,
    device_dict: dict,
    platform_info: dict,
    configs: dict,
    config_file: str = None,
    round_num: int = 1,
    fps: int = 30,
    timeout: int = 7200,
):
    """
    Run proxy pipeline benchmark container using DockerClient.

    Replaces run_container.sh functionality with Python DockerClient API.
    Uses consolidated utilities from esq/utils/media/ instead of local shell scripts.

    Args:
        docker_client: DockerClient instance
        container_name: Container name for tracking
        image_name: Docker image name
        image_tag: Docker image tag
        benchmark_script: Benchmark script name (e.g., "lpr_benchmark")
        output_dir: Path to output directory
        device_dict: Dictionary of device_id -> device_info from get_available_devices_by_category()
        platform_info: Platform detection information
        configs: Test configuration dictionary
        config_file: Optional config file path
        round_num: Round number for multiple iterations
        fps: Target FPS for benchmark
        timeout: Container execution timeout in seconds (default: 7200 = 2 hours)
                 If exceeded, container is stopped and test fails with timeout error.

    Returns:
        dict: Container execution result with keys: exit_code, container_logs_text, etc.
    """
    # Get render and user group IDs for GPU access
    render_gid = grp.getgrnam("render").gr_gid
    user_gid = os.getgid()

    # Prepare volumes
    sink_dir = os.path.join(output_dir, "sink")
    os.makedirs(sink_dir, exist_ok=True)
    ensure_dir_permissions(sink_dir, uid=os.getuid(), gid=user_gid, mode=0o775)

    # Base volumes
    volumes = {
        output_dir: {"bind": "/home/dlstreamer/output", "mode": "rw"},
        sink_dir: {"bind": "/home/dlstreamer/sink", "mode": "rw"},
    }

    # Mount models and videos directories from esq_data/data/vertical/vision/results/ppl/resources
    # Resources are stored in esq_data following FW team's recommendation for dynamic content
    # Paths are passed via configs from the test function
    models_path = configs.get("_models_path")  # Internal parameter passed from test
    videos_path = configs.get("_videos_path")  # Internal parameter passed from test

    # Mount models directory for ALL benchmarks (downloaded by resource utilities)
    if models_path and os.path.exists(models_path):
        volumes[models_path] = {"bind": "/home/dlstreamer/share/models", "mode": "ro"}
        logger.debug(f"Mounting models: {models_path} -> /home/dlstreamer/share/models")
    else:
        logger.warning(f"Models path not found or not provided: {models_path}")

    # Mount videos directory for ALL benchmarks (downloaded by resource utilities)
    # Note: Must be read-write (rw) because gst_loop_mp4.sh/gst_lpr_loop_mp4.sh scripts
    # create processed video files (e.g., *_180s_*.mp4, *_1min.mp4) in this directory
    if videos_path and os.path.exists(videos_path):
        volumes[videos_path] = {"bind": "/home/dlstreamer/sample_video", "mode": "rw"}
        logger.debug(f"Mounting videos: {videos_path} -> /home/dlstreamer/sample_video")
    else:
        logger.warning(f"Videos path not found or not provided: {videos_path}")

    # Add config file if specified
    if config_file and config_file != "none":
        if os.path.exists(config_file):
            config_basename = os.path.basename(config_file)
            volumes[config_file] = {"bind": f"/home/dlstreamer/{config_basename}", "mode": "ro"}

    # Auto-detect display settings using shared utility
    display, display_available = detect_display_settings(logger)
    if not display_available:
        logger.warning(
            "No X11 display detected. Will auto-fallback to fakesink (headless mode). "
            "Set DISPLAY environment variable for display output."
        )

    # Determine display setting with auto-fallback before preparing env/volumes
    config_display_output = configs.get("display_output")
    display_enabled = determine_display_output(
        config_display_output=config_display_output,
        display_available=display_available,
        logger=logger,
    )

    environment = {
        "DEVICES_LIST": " ".join(device_dict.keys()),
        "PL_NAME": benchmark_script,
        "OUTPUT_DIR": "/home/dlstreamer/output",
        "ROUND": str(round_num),
        "FPS": str(fps),
    }

    # Pass search algorithm to container ("adaptive" or "linear")
    # Default to "adaptive" for faster convergence; override in profile for debugging
    search_algorithm = configs.get("search_algorithm", "adaptive")
    environment["SEARCH_ALGORITHM"] = search_algorithm
    if search_algorithm == "adaptive":
        logger.info("FPS-Guided Adaptive Search enabled for this test")

    # Mount X11 volumes and environment only when display output is enabled.
    if display_enabled:
        volumes.update(get_x11_volumes(display, logger))
        environment.update(get_x11_environment(display, display_enabled))

    # GPU devices
    container_devices = ["/dev/dri:/dev/dri"]
    if os.path.exists("/dev/accel"):
        container_devices.append("/dev/accel:/dev/accel")

    # Build command - run parallel benchmark script
    # The script expects device names in canonical format (e.g., iGPU, dGPU.0, dGPU.1, CPU, NPU)
    # Convert OpenVINO device format to canonical format using actual device types
    from esq.utils.media.validation import normalize_device_name

    # Build canonical device mapping using actual device types (not positional assumptions)
    dgpu_index = 0
    device_args = []
    for device_id, device_info in device_dict.items():
        device_type = device_info.get("device_type")
        canonical_name = normalize_device_name(device_id, device_type)

        # If discrete GPU, add sequential index
        if canonical_name == "dGPU":
            canonical_name = f"dGPU.{dgpu_index}"
            dgpu_index += 1

        device_args.append(canonical_name)
        logger.debug(f"Device {device_id} (Type={device_type}) mapped to {canonical_name}")

    logger.debug(f"Normalized devices for benchmark: {list(device_dict.keys())} → {device_args}")

    # Display output: 0=fakesink (no display), 1=xvimagesink (display enabled)
    # Use the auto-detected display setting determined earlier
    display_output = "1" if display_enabled else "0"
    is_mtl = "true" if platform_info.get("is_mtl", False) else "false"
    has_igpu = "true" if platform_info.get("has_igpu", False) else "false"
    cfg_file_arg = config_file if config_file and config_file != "none" else "none"

    # Force entrypoint to bash because FW custom base images may define
    # ENTRYPOINT to a Python CLI (e.g., main.py baseline/total). Without
    # overriding entrypoint, command below is treated as CLI args and fails.
    entrypoint = "/bin/bash"
    command = [
        "./run_proxy_pipeline_benchmark_parallel.sh",
        *device_args,
        display_output,
        is_mtl,
        has_igpu,
        cfg_file_arg,
        benchmark_script,
    ]

    logger.debug(f"Running container {container_name}")
    logger.debug(f"Command: {' '.join(command)}")
    logger.debug(f"Devices: {container_devices}")
    logger.debug(f"Environment: {environment}")

    try:
        # Use DockerClient.run_container in batch mode
        # Run as dlstreamer (non-root) with specific caps instead of privileged mode
        # RAM is capped so a runaway pipeline is OOM-killed inside the container, not the host
        with cap_container_memory(docker_client, container_name):
            result = docker_client.run_container(
                name=container_name,
                image=f"{image_name}:{image_tag}",
                entrypoint=entrypoint,
                command=command,
                volumes=volumes,
                devices=container_devices,
                environment=environment,
                group_add=[render_gid, user_gid],
                cap_add=["PERFMON", "SYS_ADMIN"],  # Required for GPU access and performance monitoring (intel_gpu_top, xpu-smi)
                network_mode="host",  # Required for inter-process communication
                ipc_mode="host",  # Required for shared memory
                working_dir="/home/dlstreamer",
                mode="batch",
                detach=True,  # Required for batch mode
                remove=True,  # Remove container after completion to free resources
                attach_logs=True,  # Attach logs to Allure report
                timeout=timeout,  # Container-level timeout from profile config
            )

        exit_code = result.get("container_info", {}).get("exit_code", 1)
        logger.info(f"Container {container_name} completed with exit code: {exit_code}")

        return result

    except Exception as e:
        logger.error(f"Failed to run container {container_name}: {e}")
        import traceback as tb

        allure.attach(
            tb.format_exc(),
            name=f"Container Execution Error - {container_name}",
            attachment_type=allure.attachment_type.TEXT,
        )
        raise


@allure.title("Proxy Pipeline Benchmark Test")
def test_proxy_pipelines(
    request,
    configs,
    cached_result,
    cache_result,
    get_kpi_config,
    validate_test_results,
    summarize_test_results,
    validate_system_requirements_from_configs,
    execute_test_with_cache,
    prepare_test,
):
    # Request
    test_name = request.node.name.split("[")[0]

    # Parameters
    test_id = configs.get("test_id", test_name)
    test_display_name = configs.get("display_name", test_name)
    suite_name = configs.get("pptest", "SmartAIRunner")
    force_run = configs.get("force_run", False)  # Control whether to force re-run even if results exist

    logger.info(f"Starting Proxy Pipelines Benchmark Runner: {test_display_name} (force_run={force_run})")

    dockerfile_name = configs.get("dockerfile_name", "Dockerfile")
    docker_image_tag = f"{configs.get('container_image', 'proxy_pl_bm_runner')}:{configs.get('image_tag', '1.0')}"
    timeout = int(configs.get("timeout", 300))
    devices = configs.get("devices", "igpu")
    device_categories = _normalize_device_categories(devices)
    _skip_unsupported_metro_dgpu(device_categories)
    devices = ",".join(device_categories)

    # Setup
    test_dir = os.path.dirname(os.path.abspath(__file__))
    docker_dir = os.path.join(test_dir, test_container_path)
    logger.info(f"Docker directory: {docker_dir}")

    # Use CORE_DATA_DIR for results and resources: esq_data/data/vertical/vision/results/ppl
    core_data_dir_tainted = os.environ.get("CORE_DATA_DIR", os.path.join(os.getcwd(), "esq_data"))
    core_data_dir = "".join(c for c in core_data_dir_tainted)
    data_dir = os.path.join(core_data_dir, "data", "vertical", "vision")
    pp_results = os.path.join(data_dir, "results", "ppl")

    # Initialize failure tracking before any operations that could fail
    test_failed = False
    failure_message = ""

    try:
        os.makedirs(pp_results, exist_ok=True)
    except (OSError, PermissionError) as dir_error:
        test_failed = True
        failure_message = (
            f"Failed to create results directory: {type(dir_error).__name__}: {str(dir_error)}. "
            f"Path: {pp_results}. "
            f"Check file system permissions and available disk space."
        )
        logger.error(failure_message, exc_info=True)

    # Create resources directory for models and videos under esq_data (FW team recommendation)
    resources_dir = os.path.join(pp_results, "resources")

    if not test_failed:
        try:
            os.makedirs(resources_dir, exist_ok=True)
            ensure_dir_permissions(resources_dir, uid=os.getuid(), gid=os.getgid(), mode=0o775)
        except (OSError, PermissionError) as dir_error:
            test_failed = True
            failure_message = (
                f"Failed to create/configure resources directory: {type(dir_error).__name__}: {str(dir_error)}. "
                f"Path: {resources_dir}. "
                f"Check file system permissions."
            )
            logger.error(failure_message, exc_info=True)

    # Get test suite configuration and download resources
    # Handle ALL failures gracefully instead of breaking the test (network, permissions, imports, etc.)
    if not test_failed:
        try:
            test_suite, csvlist, models_path, videos_path = proxy_pl_suite(suite_name, resources_dir)
        except (RuntimeError, ImportError, OSError, PermissionError) as setup_error:
            test_failed = True
            error_type = type(setup_error).__name__

            # Categorize error for better diagnostics
            if isinstance(setup_error, ImportError):
                error_category = "Import error - resource downloader module not available"
            elif isinstance(setup_error, (OSError, PermissionError)):
                error_category = "File system error - directory creation or permission issue"
            else:  # RuntimeError
                error_category = "Resource download failure"

            failure_message = (
                f"Test setup failed ({error_category}): {error_type}: {str(setup_error)}. "
                f"Suite: {suite_name}. "
                f"Possible causes: network issues, missing dependencies, or file system permissions. "
                f"Check logs for detailed error and verify system configuration."
            )
            logger.error(failure_message, exc_info=True)
            # Set dummy values to allow test to continue to N/A result reporting
            test_suite = "None"
            csvlist = []
            models_path = None
            videos_path = None
        except Exception as unexpected_error:
            # Catch any other unexpected exceptions to prevent test breakage
            test_failed = True
            error_type = type(unexpected_error).__name__
            failure_message = (
                f"Unexpected error during test setup: {error_type}: {str(unexpected_error)}. "
                f"Suite: {suite_name}. "
                f"Check logs for full stack trace and error details."
            )
            logger.error(failure_message, exc_info=True)
            # Set dummy values to allow test to continue to N/A result reporting
            test_suite = "None"
            csvlist = []
            models_path = None
            videos_path = None
    else:
        # Directory creation failed - set dummy values
        test_suite = "None"
        csvlist = []
        models_path = None
        videos_path = None

    # Ensure directories have correct permissions (if not already failed)
    if not test_failed:
        try:
            ensure_dir_permissions(pp_results, uid=os.getuid(), gid=os.getgid(), mode=0o775)
        except (OSError, PermissionError) as perm_error:
            test_failed = True
            failure_message = (
                f"Failed to set directory permissions: {type(perm_error).__name__}: {str(perm_error)}. "
                f"Path: {pp_results}. "
                f"Check file system permissions."
            )
            logger.error(failure_message, exc_info=True)

    # Step 1: Validate system requirements (CPU, memory, storage, Docker, etc.)
    # This will skip the test if requirements are not met (test framework decision)
    validate_system_requirements_from_configs(configs)

    # Step 2: Get available devices based on device categories
    logger.info(f"Configured device categories: {device_categories}")
    device_dict = get_available_devices_by_category(device_categories=device_categories)

    logger.debug(f"Available devices: {device_dict}")

    # Step 3: Handle missing hardware with N/A metrics (graceful failure, not skip)
    if not device_dict:
        logger.warning(
            f"Required {devices.upper()} hardware not available on this platform. "
            f"Test will complete with N/A metrics (hardware requirement not met)."
        )

        # Create N/A result immediately since hardware is not available
        metrics = _create_proxy_pipeline_metrics(suite_name, value="N/A", unit="")

        results = Result.from_test_config(
            configs=configs,
            parameters={
                "timeout(s)": timeout,
                "display_name": test_display_name,
                "suite_name": suite_name,
                "devices": devices,
            },
            metrics=metrics,
            metadata={
                "status": "N/A",
                "failure_reason": (
                    f"Required {devices.upper()} hardware not available on this platform. "
                    f"System does not meet hardware requirement: {devices}_required=true"
                ),
            },
        )

        # Summarize with N/A status
        summarize_test_results(
            results=results,
            test_name=test_name,
            configs=configs,
            get_kpi_config=get_kpi_config,
        )

        # Fail test with clear message (ensures proper reporting)
        failure_msg = (
            f"Required {devices.upper()} hardware not available on this platform. "
            f"System does not meet hardware requirement: {devices}_required=true. "
            f"Test completed with N/A metrics."
        )
        logger.error(f"Test failed: {failure_msg}")
        pytest.fail(failure_msg)

    # Step 4: Handle download failures with N/A metrics (graceful failure, not crash)
    if test_failed:
        logger.error("Download failure detected - reporting N/A metrics")

        # Create N/A result for download failure
        metrics = _create_proxy_pipeline_metrics(suite_name, value="N/A", unit="")

        results = Result.from_test_config(
            configs=configs,
            parameters={
                "timeout(s)": timeout,
                "display_name": test_display_name,
                "suite_name": suite_name,
                "devices": devices,
            },
            metrics=metrics,
            metadata={
                "status": "N/A",
                "failure_reason": failure_message,
            },
        )

        # Summarize with N/A status
        summarize_test_results(
            results=results,
            test_name=test_name,
            configs=configs,
            get_kpi_config=get_kpi_config,
        )

        # Fail test with clear message (ensures proper reporting)
        logger.error(f"Test failed due to download error: {failure_message}")
        pytest.fail(failure_message)

    # Log detailed device information
    for device_id, device_info in device_dict.items():
        logger.debug(f"Device {device_id}: Type={device_info['device_type']}, Name={device_info['full_name']}")

    docker_client = DockerClient()

    # Cleanup stale containers from previous interrupted runs
    container_prefix = configs.get("container_image", "proxy_pl_bm_runner")
    logger.info(f"Cleaning up stale containers with prefix: {container_prefix}")
    try:
        docker_client.cleanup_containers_by_name_pattern(container_prefix)
    except Exception as cleanup_error:
        logger.warning(f"Failed to cleanup stale containers: {cleanup_error}")

    # Initialize variables for finally block and exception handlers (moved to top for broader coverage)
    # Note: test_failed and failure_message already initialized earlier for download failure handling
    results = None
    container_name = None  # Track container for cleanup on interrupts

    try:
        # Step 3: Prepare test environment
        def prepare_assets():
            # Access outer scope variables
            nonlocal devices, docker_image_tag, dockerfile_name, docker_dir, timeout

            # Build 1: Get FW custom device-specific images from dlstreamer preparation
            from esq.suites.ai.vision.src.dlstreamer.preparation import (
                prepare_assets as prepare_dlstreamer_assets,
            )

            test_dir_abs = os.path.dirname(os.path.abspath(__file__))
            # Navigate to ai/vision to access dlstreamer src
            ai_vision_dir = os.path.join(test_dir_abs, "..", "..", "ai", "vision")
            src_dir = os.path.join(ai_vision_dir, "src")

            # Setup models/videos dirs for dlstreamer prep
            core_data_dir_tainted = os.environ.get("CORE_DATA_DIR", os.path.join(os.getcwd(), "esq_data"))
            core_data_dir = "".join(c for c in core_data_dir_tainted)
            prep_models_dir = os.path.join(core_data_dir, "data", "ai", "vision", "models")
            prep_videos_dir = os.path.join(core_data_dir, "data", "ai", "vision", "videos")

            logger.info("Build 1: Preparing FW custom device-specific DLStreamer images...")
            dlstreamer_result = prepare_dlstreamer_assets(
                configs=configs,
                models_dir=prep_models_dir,
                videos_dir=prep_videos_dir,
                src_dir=src_dir,
                docker_client=docker_client,
                docker_image_tag_analyzer="test-dlstreamer-analyzer:latest",
                docker_image_tag_utils="test-dlstreamer-utils:latest",
                docker_container_prefix="test",
            )

            fw_container_config = dlstreamer_result.metadata.get("container_config", {})
            logger.info(f"FW custom images available: {list(fw_container_config.keys())}")

            # Build 2: Select FW custom image based on devices/capabilities
            fw_custom_base_image = fw_container_config.get("analyzer_image", "intel/dlstreamer:2025.2.0-ubuntu24")

            # Determine if this run can leverage NPU image.
            # Important: LPR may run with iGPU/dGPU as primary device but still use
            # NPU in mixed modes, so profile device categories may not include "npu".
            from sysagent.utils.system.hardware import collect_hardware_info

            hardware_info = collect_hardware_info()
            npu_info = hardware_info.get("npu", {}) if isinstance(hardware_info, dict) else {}
            npu_devices = npu_info.get("devices", []) if isinstance(npu_info, dict) else []

            has_npu_from_device_dict = any(
                "npu" in (info.get("device_type") or "").lower() for info in device_dict.values()
            )
            has_npu_platform = bool(npu_devices)
            has_npu_device = has_npu_from_device_dict or has_npu_platform
            is_lpr_runner = suite_name == "LPRAIRunner" or configs.get("pptest") == "LPRAIRunner"

            # Check if any requested device category explicitly includes NPU
            devices_lower = [d.lower() for d in device_categories]
            if any("npu" in d for d in devices_lower) or (is_lpr_runner and has_npu_device):
                fw_custom_base_image = fw_container_config.get(
                    "npu_analyzer_image",
                    fw_container_config.get("analyzer_image", "intel/dlstreamer:2025.2.0-ubuntu24"),
                )
                logger.info(
                    "Using NPU custom image for proxy pipeline "
                    f"(explicit_npu={'yes' if any('npu' in d for d in devices_lower) else 'no'}, "
                    f"lpr_runner={'yes' if is_lpr_runner else 'no'}, has_npu_device={'yes' if has_npu_device else 'no'}, "
                    f"platform_npu={'yes' if has_npu_platform else 'no'}, filtered_npu={'yes' if has_npu_from_device_dict else 'no'})"
                )
            elif any(("gpu" in d) or (d in ["igpu", "dgpu"]) for d in devices_lower):
                # Use dGPU image only when this test actually targets dGPU.
                has_explicit_dgpu_request = any("dgpu" in d for d in devices_lower)
                has_selected_discrete_device = any(
                    "discrete" in (info.get("device_type") or "").lower() for info in device_dict.values()
                )

                if has_explicit_dgpu_request or has_selected_discrete_device:
                    fw_custom_base_image = fw_container_config.get(
                        "dgpu_analyzer_image",
                        fw_container_config.get("analyzer_image", "intel/dlstreamer:2025.2.0-ubuntu24"),
                    )
                    logger.info(
                        "Using dGPU custom image for proxy pipeline "
                        f"(explicit_dgpu={'yes' if has_explicit_dgpu_request else 'no'}, "
                        f"selected_discrete={'yes' if has_selected_discrete_device else 'no'})"
                    )

            logger.info(f"Using FW image as base for proxy pipeline test: {fw_custom_base_image}")

            docker_nocache = configs.get("docker_nocache", False)
            logger.info(f"Docker build cache setting: nocache={docker_nocache}")
            logger.info(
                f"Build 2: Building test suite image '{docker_image_tag}' on top of FW custom image..."
            )

            # Validate platform and detect device types using Python validation
            logger.info("Validating platform configuration...")
            platform_info = detect_platform_type()
            logger.debug(
                f"Platform detection: iGPU={platform_info['has_igpu']}, "
                f"dGPU_count={platform_info['dgpu_count']}, MTL={platform_info['is_mtl']}"
            )

            # Use extended Docker build context to include shared utilities
            # Build context set to esq/ directory to access utils/media/ directly
            logger.info("Preparing Docker build with extended build context...")

            test_file_dir = Path(__file__).resolve().parent

            # Dockerfile path relative to esq/ build context
            relative_dockerfile = "suites/vertical/vision/src/containers/proxy_pipeline_benchmark/Dockerfile"

            build_context_dir = _resolve_esq_build_context(test_file_dir, relative_dockerfile)
            logger.debug(f"Build context directory: {build_context_dir}")
            logger.debug(f"Relative Dockerfile path: {relative_dockerfile}")

            dockerfile_full_path = build_context_dir / relative_dockerfile
            dockerfile_version = int(dockerfile_full_path.stat().st_mtime)
            if ":" in docker_image_tag:
                image_repo, image_ver = docker_image_tag.split(":", 1)
                docker_image_tag = f"{image_repo}:{image_ver}-df{dockerfile_version}"
            else:
                docker_image_tag = f"{docker_image_tag}:df{dockerfile_version}"
            logger.info(f"Using Dockerfile-versioned image tag: {docker_image_tag}")

            build_args = {
                "COMMON_BASE_IMAGE": fw_custom_base_image,  # FW custom image
            }

            build_result = docker_client.build_image(
                path=str(build_context_dir),
                tag=docker_image_tag,
                nocache=docker_nocache,
                dockerfile=relative_dockerfile,
                buildargs=build_args,
            )

            _verify_proxy_image_x11_tools(docker_client, docker_image_tag)

            container_config = {
                "image_id": build_result.get("image_id", ""),
                "image_tag": docker_image_tag,
                "timeout": timeout,
                "dockerfile": os.path.join(docker_dir, dockerfile_name),
                "build_path": docker_dir,
            }

            result = Result(
                metadata={
                    "status": True,
                    "container_config": container_config,
                    "Timeout (s)": timeout,
                    "Display Name": test_display_name,
                }
            )

            return result

    except KeyboardInterrupt:
        failure_message = (
            f"User interrupt (Ctrl+C) detected during Proxy Pipeline test preparation. "
            f"Test: {test_display_name}, Suite: {suite_name}, Devices: {devices}. "
            f"Partial setup may be incomplete."
        )
        test_interrupted = True
        logger.error(failure_message)
        # No containers running yet during preparation phase
        # Cleanup will be handled by finally block if needed
        raise  # Re-raise KeyboardInterrupt to propagate to caller

    except Exception as e:
        test_failed = True
        failure_message = (
            f"Unexpected error during test preparation: {type(e).__name__}: {str(e)}. "
            f"Test: {test_display_name}, Suite: {suite_name}, Docker image: {docker_image_tag}. "
            f"Check logs for full stack trace and error details."
        )
        logger.error(failure_message, exc_info=True)
        logger.debug(f"Preparation context - Docker dir: {docker_dir}")

        # Attach traceback to Allure report
        try:
            import traceback

            tb_str = traceback.format_exc()
            allure.attach(
                tb_str,
                name=f"Preparation Exception Traceback - {suite_name}",
                attachment_type=allure.attachment_type.TEXT,
            )
        except Exception as attach_error:
            logger.debug(f"Failed to attach traceback: {attach_error}")
        # Don't raise yet - create N/A result below

    try:
        prepare_test(test_name=test_name, configs=configs, prepare_func=prepare_assets, name="proxy_pl_assets")
    except Exception as prep_error:
        # Handle docker build or other preparation failures
        test_failed = True
        failure_message = (
            f"Test preparation failed during asset setup: {type(prep_error).__name__}: {str(prep_error)}. "
            f"Possible causes: Docker build failure, network issues, or dependency problems. "
            f"Docker image: {docker_image_tag}, Suite: {suite_name}. "
            f"Check logs for detailed error and verify Docker daemon is running."
        )
        logger.error(failure_message, exc_info=True)
        logger.debug(f"Preparation failed - Docker dir: {docker_dir}, Timeout: {timeout}s")

    # If preparation failed, return N/A metrics immediately
    if test_failed:
        metrics = _create_proxy_pipeline_metrics(suite_name, value="N/A", unit=None)

        results = Result.from_test_config(
            configs=configs,
            parameters={
                "timeout(s)": timeout,
                "display_name": test_display_name,
                "suite_name": suite_name,
                "devices": devices,
            },
            metrics=metrics,
            metadata={
                "status": "N/A",
                "failure_reason": failure_message,
            },
        )

        # Summarize with N/A status and exit
        summarize_test_results(
            results=results,
            test_name=test_name,
            configs=configs,
            get_kpi_config=get_kpi_config,
        )
        pytest.fail(failure_message)

    # Initialize results template using from_test_config for automatic metadata application
    results = Result.from_test_config(
        configs=configs,
        parameters={
            "timeout(s)": timeout,
            "display_name": test_display_name,
            "suite_name": suite_name,
        },
    )

    try:

        def run_test():
            # Define metrics with N/A as initial values (unit will be set when value is populated)
            metrics = _create_proxy_pipeline_metrics(suite_name, value="N/A", unit=None)

            # Initialize result template using from_test_config for automatic metadata application
            result = Result.from_test_config(
                configs=configs,
                parameters={
                    "test_id": test_id,
                    "suite_name": suite_name,
                    "devices": devices,
                    "display_name": test_display_name,
                },
                metrics=metrics,
                metadata={
                    "status": "N/A",
                },
            )

            # Check if devices are available
            if not device_dict:
                error_msg = (
                    f"No available devices found for configured device category: '{devices}'. "
                    f"Expected device types: {devices}. "
                    f"Verify hardware availability and driver installation (Intel GPU drivers required)."
                )
                logger.error(error_msg)
                logger.debug(f"Test configuration - device category: {devices}, display_name: {test_display_name}")
                result.metadata["failure_reason"] = error_msg
                return result

            # Log detailed device information and execute test for each device
            try:
                # Check if CSV results already exist for this specific test suite
                csv_exists = all(Path(f"{pp_results}/{csv_file}").exists() for csv_file in csvlist)

                # Determine if we need to run the benchmark
                should_run_benchmark = not csv_exists or force_run

                if should_run_benchmark:
                    if force_run and csv_exists:
                        logger.info(f"Force run enabled. Re-running {suite_name} benchmark for all devices...")
                        # Clean up existing CSV files to start fresh
                        for csv_file in csvlist:
                            csv_path = Path(f"{pp_results}/{csv_file}")
                            if csv_path.exists():
                                logger.info(f"Removing existing CSV file: {csv_file}")
                                csv_path.unlink()
                    elif not csv_exists:
                        logger.info(f"CSV files not found. Running {suite_name} benchmark for all devices...")

                    # Run container using DockerClient API (replaces execute_shell_script)
                    logger.info(
                        f"Running {suite_name} benchmark using DockerClient. "
                        f"Testing devices: {list(device_dict.keys())}"
                    )

                    # Detect platform information
                    platform_info = detect_platform_type()
                    logger.debug(
                        f"Platform info: iGPU={platform_info['has_igpu']}, "
                        f"dGPU_count={platform_info['dgpu_count']}, MTL={platform_info['is_mtl']}"
                    )

                    # Initialize CSV files before running container
                    # The container's update_csv function requires CSV files to exist with headers
                    logger.info(f"Initializing CSV files for {suite_name}: {csvlist}")
                    _initialize_csv_files(pp_results, csvlist)

                    # Run container using helper function
                    try:
                        # Pass resource paths through configs for volume mounting
                        configs_with_paths = {**configs, "_models_path": models_path, "_videos_path": videos_path}

                        container_name = f"{configs.get('container_image', 'proxy_pl_bm_runner')}_{suite_name}"
                        # Get timeout from profile config (default 7200s = 2 hours)
                        container_timeout = int(configs.get("timeout", 7200))
                        logger.debug(f"Container timeout set to {container_timeout}s from profile config")

                        resolved_image_name = configs.get("container_image", "proxy_pl_bm_runner")
                        resolved_image_tag = configs.get("image_tag", "1.0")
                        if isinstance(docker_image_tag, str) and ":" in docker_image_tag:
                            resolved_image_name, resolved_image_tag = docker_image_tag.rsplit(":", 1)

                        logger.info(
                            "Using resolved proxy image for run: "
                            f"{resolved_image_name}:{resolved_image_tag}"
                        )

                        container_result = _run_proxy_pipeline_container(
                            docker_client=docker_client,
                            container_name=container_name,
                            image_name=resolved_image_name,
                            image_tag=resolved_image_tag,
                            benchmark_script=test_suite,
                            output_dir=pp_results,
                            device_dict=device_dict,
                            platform_info=platform_info,
                            configs=configs_with_paths,
                            config_file=None,
                            round_num=1,
                            fps=30,
                            timeout=container_timeout,
                        )

                        # Check if container execution failed
                        exit_code = container_result.get("container_info", {}).get("exit_code", 1)
                        if exit_code != 0:
                            error_msg = (
                                f"Container execution failed for suite '{suite_name}' (exit code: {exit_code}). "
                                f"Container: {container_name}. "
                                f"Check attached container logs for error details."
                            )
                            logger.error(error_msg)
                            result.metadata["failure_reason"] = error_msg
                            result.metadata["status"] = "N/A"
                            return result
                    except Exception as container_err:
                        error_msg = (
                            f"Failed to run container for suite '{suite_name}': {type(container_err).__name__}: {str(container_err)}. "
                            f"Check logs for detailed error information."
                        )
                        logger.error(error_msg, exc_info=True)
                        result.metadata["failure_reason"] = error_msg
                        result.metadata["status"] = "N/A"
                        return result

                else:
                    logger.info(
                        f"CSV results already exist for {suite_name}. Skipping benchmark execution (use force_run=True to override)."
                    )

                    # Log which devices have results in the CSV
                    for device_id, device_info in device_dict.items():
                        logger.info(
                            f"Device {device_id}: Type={device_info['device_type']}, Name={device_info['full_name']}"
                        )

                # Process CSV files to extract metrics
                for csv_filename in csvlist:
                    csv_file_path = Path(f"{pp_results}/{csv_filename}")
                    if csv_file_path.exists():
                        logger.info(f"Processing CSV file: {csv_filename}")

                        try:
                            import pandas as pd

                            # Try reading CSV with header first (default pandas behavior)
                            has_header = False
                            df = None
                            try:
                                df = pd.read_csv(csv_file_path)
                                # Check if dataframe has data rows (not just header)
                                if not df.empty and len(df.columns) > 3:
                                    # Successfully read with headers and has data
                                    has_header = True
                                    logger.debug(f"CSV read with headers. Columns: {list(df.columns)}, Rows: {len(df)}")
                                elif df.empty:
                                    # CSV has only headers, no data rows
                                    logger.warning(f"CSV file contains only headers, no data rows: {csv_filename}")
                                    continue  # Skip to next CSV file
                                else:
                                    # Insufficient columns, try without header
                                    df = pd.read_csv(csv_file_path, header=None)
                                    logger.debug("CSV read without headers (insufficient columns)")
                            except Exception as e:
                                # Failed to read with header, try without
                                logger.debug(f"Failed to read CSV with header, trying without: {e}")
                                try:
                                    df = pd.read_csv(csv_file_path, header=None)
                                    has_header = False
                                except Exception as e2:
                                    logger.error(f"Failed to read CSV {csv_filename} in any format: {e2}")
                                    continue  # Skip to next CSV file

                            if df is not None and not df.empty:
                                # Normalize column names (strip spaces) - CSV has inconsistent spacing
                                if has_header:
                                    df.columns = [col.strip() for col in df.columns]
                                    logger.debug(f"Normalized column names: {list(df.columns)}")

                                # Select best result based on max_streams (highest AI Channels value)
                                if has_header:
                                    # CSV has header - use column names
                                    # Find row with maximum AI Channels (best device)
                                    best_row_idx = 0
                                    if "AI Channels" in df.columns:
                                        # Convert to numeric, handling N/A values
                                        df["AI Channels_numeric"] = pd.to_numeric(
                                            df["AI Channels"], errors="coerce"
                                        ).fillna(0)
                                        best_row_idx = df["AI Channels_numeric"].idxmax()
                                        logger.info(
                                            f"Found {len(df)} result rows. Selecting best device "
                                            f"(row {best_row_idx}) based on max AI Channels"
                                        )

                                    best_row = df.iloc[best_row_idx]

                                    logger.debug(f"CSV columns: {list(df.columns)}")
                                    logger.debug(f"Best row data: {best_row.to_dict()}")

                                    # Try to extract metrics by column name
                                    try:
                                        # Extract max streams (AI Channels = max concurrent streams tested)
                                        if "AI Channels" in df.columns:
                                            result.metrics["max_streams"].value = (
                                                int(best_row["AI Channels"])
                                                if str(best_row["AI Channels"]) != "N/A"
                                                else 0
                                            )
                                            result.metrics["max_streams"].unit = "streams"
                                            logger.info(f"Extracted max_streams={result.metrics['max_streams'].value}")
                                        elif "Streams" in df.columns:
                                            # LPR CSV uses "Streams" column instead of "AI Channels"
                                            result.metrics["max_streams"].value = (
                                                int(best_row["Streams"])
                                                if str(best_row["Streams"]) not in ["N/A", "nan", ""]
                                                else 0
                                            )
                                            result.metrics["max_streams"].unit = "streams"
                                            logger.info(
                                                f"Extracted max_streams={result.metrics['max_streams'].value} "
                                                f"from Streams column"
                                            )
                                        elif "Input Channels" in df.columns:
                                            result.metrics["max_streams"].value = int(best_row["Input Channels"])
                                            result.metrics["max_streams"].unit = "streams"
                                            logger.info(f"Extracted max_streams={result.metrics['max_streams'].value}")
                                        elif "Total_Streams" in df.columns:
                                            result.metrics["max_streams"].value = int(best_row["Total_Streams"])
                                            result.metrics["max_streams"].unit = "streams"
                                            logger.info(f"Extracted max_streams={result.metrics['max_streams'].value}")
                                        else:
                                            logger.warning(
                                                "No AI Channels/Streams/Input Channels/Total_Streams "
                                                "column found in CSV"
                                            )

                                        # Extract avg FPS from log file (not from CSV)
                                        # Map suite names to log file prefixes (must match FILE_PREFIX in run_container.sh)
                                        suite_to_log_prefix = {
                                            "LPRAIRunner": "lpr",
                                            "SmartAIRunner": "smart_nvr",
                                            "VisualAIRunner": "headed_visual_ai",
                                            "VsaasAIRunner": "ai_vsaas",
                                        }
                                        log_prefix = suite_to_log_prefix.get(
                                            suite_name, suite_name.lower().replace("airunner", "")
                                        )
                                        log_filename = f"{log_prefix}_proxy_pipeline_runner.log"
                                        log_file_path = Path(pp_results) / log_filename

                                        if log_file_path.exists():
                                            try:
                                                # Read log file and extract FPS
                                                with open(
                                                    log_file_path, "r", encoding="utf-8", errors="ignore"
                                                ) as log_f:
                                                    log_lines = log_f.readlines()

                                                # Pattern 1: "[INFO] LPR Average fps is X" or "[INFO] Average fps is X"
                                                # Pattern 2: "[PROGRESS] Pipeline completed. Average fps is X" (SmartNVR/VSaaS)
                                                # Pattern 3: "Best Average FPS: X" (final result summary)
                                                import re

                                                fps_pattern1 = r"\[INFO\]\s+(?:LPR\s+)?Average\s+fps\s+is\s+([\d.]+)"
                                                fps_pattern2 = r"\[PROGRESS\].*Average\s+fps\s+is\s+([\d.]+)"
                                                fps_pattern3 = r"Best\s+Average\s+FPS:\s+([\d.]+)"

                                                # Find all FPS values in log (from all patterns)
                                                fps_values = []
                                                best_fps = None

                                                for line in log_lines:
                                                    # Try pattern 3 first (Best Average FPS - this is the final result)
                                                    match = re.search(fps_pattern3, line, re.IGNORECASE)
                                                    if match:
                                                        best_fps = float(match.group(1))
                                                        continue

                                                    # Try pattern 1 (LPR/INFO logs)
                                                    match = re.search(fps_pattern1, line, re.IGNORECASE)
                                                    if match:
                                                        fps_values.append(float(match.group(1)))
                                                        continue

                                                    # Try pattern 2 (PROGRESS logs - SmartNVR/VSaaS)
                                                    match = re.search(fps_pattern2, line, re.IGNORECASE)
                                                    if match:
                                                        fps_values.append(float(match.group(1)))

                                                # Use Best Average FPS if available, otherwise use last FPS
                                                final_fps = (
                                                    best_fps
                                                    if best_fps is not None
                                                    else (fps_values[-1] if fps_values else None)
                                                )

                                                if final_fps is not None:
                                                    result.metrics["avg_fps"].value = final_fps
                                                    result.metrics["avg_fps"].unit = "fps"
                                                    source = (
                                                        "Best Average FPS" if best_fps is not None else "last FPS value"
                                                    )
                                                    logger.info(
                                                        f"Extracted avg_fps={final_fps} "
                                                        f"from {log_filename} ({source}, found "
                                                        f"{len(fps_values)} total FPS entries)"
                                                    )
                                                else:
                                                    logger.warning(f"No FPS in log: {log_filename}")
                                            except Exception as log_err:
                                                logger.warning(f"Failed to extract FPS from {log_filename}: {log_err}")
                                        else:
                                            logger.warning(f"Log file not found: {log_file_path}")

                                        # Extract telemetry metrics from CSV
                                        # Actual CSV format has: GPU Freq, Pkg Power (from container output)
                                        # Note: Container doesn't provide CPU/Mem/GPU Util metrics yet

                                        # GPU Frequency (MHz)
                                        if "GPU Freq" in df.columns:
                                            gpu_freq_str = str(best_row["GPU Freq"])
                                            if gpu_freq_str not in ["N/A", "nan", ""]:
                                                result.metrics["gpu_freq_mhz"].value = float(gpu_freq_str)
                                                result.metrics["gpu_freq_mhz"].unit = "MHz"
                                                logger.info(
                                                    f"Extracted GPU Freq={result.metrics['gpu_freq_mhz'].value} MHz"
                                                )

                                        # Package Power (Watts)
                                        if "Pkg Power" in df.columns:
                                            pkg_power_str = str(best_row["Pkg Power"])
                                            if pkg_power_str not in ["N/A", "nan", ""]:
                                                result.metrics["pkg_power_w"].value = float(pkg_power_str)
                                                result.metrics["pkg_power_w"].unit = "W"
                                                logger.info(
                                                    f"Extracted Pkg Power={result.metrics['pkg_power_w'].value} W"
                                                )

                                        # Duration
                                        if "Duration(s)" in df.columns:
                                            result.metrics["duration_s"].value = (
                                                float(best_row["Duration(s)"])
                                                if str(best_row["Duration(s)"]) not in ["N/A", "nan", ""]
                                                else 0.0
                                            )
                                            result.metrics["duration_s"].unit = "s"
                                            logger.info(f"Extracted duration_s={result.metrics['duration_s'].value}")

                                        logger.info(f"Extracted metrics from CSV with headers: {csv_filename}")
                                    except Exception as e:
                                        logger.error(
                                            f"Failed to extract metrics by column name from {csv_filename}: {e}",
                                            exc_info=True,
                                        )
                                        logger.debug(f"CSV columns: {list(df.columns) if has_header else 'No header'}")
                                        logger.debug(f"CSV shape: {df.shape}")
                                else:
                                    # CSV without header - use positional indices
                                    # Note: This is a fallback - prefer using CSV with headers
                                    first_row = df.iloc[0]
                                    logger.warning(
                                        "CSV without headers detected. Using positional indices for metric extraction. "
                                        "This may be unreliable - CSV should have headers for proper parsing."
                                    )

                                    if suite_name in ["LPRAIRunner"]:
                                        # LPR format: column 4 = AI Channels (max_streams), column 5 = Avg FPS
                                        if len(first_row) > 5:
                                            result.metrics["max_streams"].value = int(first_row[4])
                                            result.metrics["max_streams"].unit = "streams"
                                            result.metrics["avg_fps"].value = float(first_row[5])
                                            result.metrics["avg_fps"].unit = "fps"
                                            logger.info(
                                                f"Extracted {suite_name} metrics: max_streams={first_row[4]}, avg_fps={first_row[5]}"
                                            )
                                    else:
                                        # Smart NVR, Visual AI, VSaaS format
                                        if len(first_row) > 8:
                                            result.metrics["max_streams"].value = int(first_row[4])
                                            result.metrics["max_streams"].unit = "count"
                                            # Column 8 contains AI Channels (max concurrent streams)
                                            result.metrics["max_streams"].value = (
                                                int(first_row[8]) if str(first_row[8]) != "N/A" else 0
                                            )
                                            result.metrics["max_streams"].unit = "streams"
                                        logger.info(f"Extracted metrics: max_streams={first_row[8]}")
                            else:
                                logger.warning(f"CSV file is empty: {csv_filename}")
                        except Exception as csv_error:
                            logger.error(f"Failed to parse CSV {csv_filename}: {csv_error}", exc_info=True)
                    else:
                        logger.warning(f"CSV file not found: {csv_file_path}")

                # Check if at least one CSV was found
                found_csv = any((Path(f"{pp_results}/{csv_f}").exists() for csv_f in csvlist))
                if not found_csv:
                    error_msg = (
                        f"Results CSV files not found at expected location: {pp_results}. "
                        f"Expected files: {', '.join(csvlist)}. "
                        f"Test container may have failed to generate results. "
                        f"Check container logs for execution errors."
                    )
                    logger.error(error_msg)
                    results_dir_contents = (
                        list(Path(pp_results).iterdir()) if Path(pp_results).exists() else "Directory not found"
                    )
                    logger.debug(f"Results directory contents: {results_dir_contents}")
                    result.metadata["failure_reason"] = "Results CSV files not generated by test container"
                    result.metadata["status"] = "N/A"
                    return result

                valid_metrics = [m for m in result.metrics.values() if m.value != "N/A"]
                if not valid_metrics:
                    metric_names = list(result.metrics.keys())
                    error_msg = (
                        f"Test completed but no valid metrics were collected (all N/A). "
                        f"Expected metrics: {', '.join(metric_names)}. "
                        f"CSV files were found but metric extraction failed. "
                        f"Verify CSV format matches expected structure."
                    )
                    logger.error(error_msg)
                    result.metadata["failure_reason"] = error_msg
                    result.metadata["status"] = "N/A"
                    return result

                # If successfully processed and collected valid metrics, mark as success
                result.metadata["status"] = True
                result.metadata.pop("failure_reason", None)  # Remove failure_reason if test succeeded

            except Exception as exec_error:
                # Handle any execution errors (shell script failures, CSV parsing, etc.)
                error_msg = (
                    f"Test execution failed with exception: {type(exec_error).__name__}: {str(exec_error)}. "
                    f"Suite: {suite_name}, Devices: {devices}. "
                    f"Check logs for stack trace and detailed error information."
                )
                logger.error(error_msg, exc_info=True)
                result.metadata["failure_reason"] = error_msg
                # Metrics remain as N/A
                return result

            logger.debug(f"Test results: {json.dumps(result.to_dict(), indent=2)}")

            return result

    except KeyboardInterrupt:
        failure_message = (
            f"User interrupt (Ctrl+C) detected during test execution. "
            f"Test: {test_display_name}, Suite: {suite_name}, Devices: {devices}. "
            f"Test execution was terminated before completion."
        )
        test_interrupted = True
        logger.error(failure_message)
        # Cleanup any running containers with extended timeout for graceful shutdown
        if container_name:
            try:
                logger.debug(f"Cleaning up container: {container_name}")
                docker_client.cleanup_container(container_name, timeout=30)
                logger.debug(f"Successfully cleaned up container: {container_name}")
            except Exception as cleanup_err:
                logger.warning(
                    f"Container cleanup warning for {container_name}: {cleanup_err}. Container may need manual cleanup."
                )
        raise  # Re-raise KeyboardInterrupt to propagate to caller

    except Exception as e:
        test_failed = True
        failure_message = (
            f"Unexpected error during test execution: {type(e).__name__}: {str(e)}. "
            f"Test: {test_display_name}, Suite: {suite_name}, Devices: {devices}. "
            f"Check logs for complete stack trace and error context."
        )
        logger.error(failure_message, exc_info=True)
        logger.debug(f"Execution context - Test ID: {test_id}, Suite: {suite_name}")

        # Attach traceback to Allure report
        try:
            import traceback

            tb_str = traceback.format_exc()
            allure.attach(
                tb_str,
                name=f"Execution Exception Traceback - {suite_name}",
                attachment_type=allure.attachment_type.TEXT,
            )
        except Exception as attach_error:
            logger.debug(f"Failed to attach traceback: {attach_error}")

    finally:
        # Cleanup: Ensure Docker containers are stopped/removed even if test fails or is interrupted
        if container_name:
            try:
                logger.debug(f"Finally block: Cleaning up container {container_name}")
                docker_client.cleanup_container(container_name, timeout=30)
                logger.info(f"Finally block: Successfully cleaned up container {container_name}")
            except Exception as cleanup_err:
                logger.warning(
                    f"Finally block: Failed to cleanup container {container_name}: {cleanup_err}. "
                    "Container may require manual cleanup with 'docker rm -f'."
                )
        else:
            logger.debug("Finally block: No container to cleanup (container_name is None)")

    # Execute the test with shared fixture
    results = execute_test_with_cache(
        cached_result=cached_result,
        cache_result=cache_result,
        test_name=test_name,
        configs=configs,
        run_test_func=run_test,
    )

    # Handle N/A status (missing hardware or test failures)
    if results.metadata.get("status") == "N/A" and "failure_reason" in results.metadata:
        failure_msg = results.metadata["failure_reason"]

        # Check if failure is due to missing hardware (not a test execution error)
        is_hardware_missing = "No available devices found" in failure_msg

        if is_hardware_missing:
            logger.error(f"Test failed - hardware not available: {failure_msg}")
            logger.info(f"Test summary - ID: {test_id}, Suite: {suite_name}, Devices: {devices}")
            logger.info(f"N/A metrics will be reported for {devices.upper()} (hardware not present)")
        else:
            # Actual test execution error - log as error
            logger.error(f"Test failed with N/A status: {failure_msg}")
            logger.info(f"Test summary - ID: {test_id}, Suite: {suite_name}, Devices: {devices}")

        summarize_test_results(
            results=results,
            test_name=test_name,
            configs=configs,
            get_kpi_config=get_kpi_config,
        )

        pytest.fail(f"Proxy Pipeline test failed - {failure_msg}")

    # Validate test results against KPIs
    validate_test_results(results=results, configs=configs, get_kpi_config=get_kpi_config, test_name=test_name)

    try:
        logger.info(f"Generating test result visualizations (always executed) Results: {results}")

        # Summarize results using the shared fixture
        summarize_test_results(
            results=results,
            test_name=test_name,
            configs=configs,
            get_kpi_config=get_kpi_config,
        )
    except Exception as summary_error:
        error_msg = (
            f"Test result summarization failed: {type(summary_error).__name__}: {str(summary_error)}. "
            f"Test execution completed but report generation failed. "
            f"Results may be incomplete in final report."
        )
        logger.error(error_msg, exc_info=True)
        logger.debug(f"Summary context - Results dir: {pp_results}, Suite: {suite_name}")

    # Attach artifacts (CSV files and tar archives) for all devices - works for both success and failure cases
    try:
        for csvf in csvlist:
            csv_file_path = Path(f"{pp_results}/{csvf}")
            if csv_file_path.exists():
                try:
                    file_name = os.path.basename(csv_file_path)
                    with open(csv_file_path, "rb") as f:
                        allure.attach(
                            f.read(),
                            name=f"Proxy Pipeline Results - {file_name}",
                            attachment_type=allure.attachment_type.CSV,
                        )
                    logger.debug(f"Attached CSV file: {file_name}")

                    # NOTE: Inline chart generation DISABLED
                    # Charts are generated centrally at end via _generate_proxy_pipeline_charts()
                    # This avoids duplicate/conflicting chart generation

                except Exception as attach_error:
                    logger.warning(f"Failed to attach CSV {csvf}: {attach_error}")
            else:
                logger.debug(f"CSV file not found: {csv_file_path}")

        # Attach log files for all suites
        suite_to_log_prefix = {
            "LPRAIRunner": "lpr",
            "SmartAIRunner": "smart_nvr",
            "VisualAIRunner": "headed_visual_ai",
            "VsaasAIRunner": "ai_vsaas",
        }

        for suite_name_check, log_prefix in suite_to_log_prefix.items():
            log_filename = f"{log_prefix}_proxy_pipeline_runner.log"
            log_file_path = Path(pp_results) / log_filename

            if log_file_path.exists():
                try:
                    with open(log_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        allure.attach(
                            f.read(),
                            name=f"Proxy Pipeline Log - {suite_name_check}",
                            attachment_type=allure.attachment_type.TEXT,
                        )
                    logger.debug(f"Attached log file: {log_filename}")
                except Exception as log_attach_error:
                    logger.warning(f"Failed to attach log {log_filename}: {log_attach_error}")

        # Attach tar archive if it exists (for LPR suite)
        tar_file_path = Path(f"{pp_results}/lpr_proxy_pipeline_runner.tar.gz")
        if tar_file_path.exists():
            try:
                file_name = os.path.basename(tar_file_path)
                with open(tar_file_path, "rb") as f:
                    allure.attach(
                        f.read(), name=f"LPR Pipeline Archive - {file_name}", attachment_type="application/gzip"
                    )
                logger.debug(f"Attached tar archive: {file_name}")
            except Exception as attach_error:
                logger.warning(f"Failed to attach tar archive: {attach_error}")
        else:
            logger.debug(f"Tar archive not found: {tar_file_path}")

    except Exception as attach_error:
        logger.warning(f"Failed to attach artifacts: {type(attach_error).__name__}: {str(attach_error)}")

    # Generate and attach performance charts with multi-model support
    logger.info(f"Generating performance charts for {suite_name}...")
    _generate_proxy_pipeline_charts(pp_results=pp_results, suite_name=suite_name, configs=configs, logger=logger)

    if test_failed:
        pytest.fail(failure_message)
