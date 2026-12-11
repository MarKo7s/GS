"""File log for GS runs. Does not import the engine."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from ..config import logger_dir, logger_filename

_LOGGER_NAME = "gs"
_ready = False


def log_dir() -> Path:
    """``%PROGRAMDATA%/LAB/algorithms/GS/logger`` from appSettings.json."""
    return logger_dir()


def _passed(value) -> str:
    return "PASSED" if bool(value) else "FAIL"


def _percent(value) -> str:
    if value is None:
        return ""
    return f"{float(value) * 100:.2f}"


def _pixels(value) -> str:
    if value is None:
        return ""
    return f"{float(value):.0f} px"


def _coverage_length(radius_px, properties: dict) -> str:
    """Pixel radius times the SLM pitch after downscale, in mm or µm."""
    if radius_px is None:
        return ""
    pitch = properties.get("slm_pixel_size_um")
    downscale = properties.get("downscale")
    if pitch is None or downscale is None:
        return _pixels(radius_px)
    length_um = float(radius_px) * float(pitch) * float(downscale)
    if abs(length_um) >= 1000.0:
        return f"{length_um * 1e-3:.2f} mm"
    return f"{length_um:.1f} um"


def _feasibility_lines(properties: dict) -> list[str]:
    bar = "--------------------------------"
    if "setup_feasible" not in properties:
        return ["Feasibility setup integrity check: not run"]
    na = properties.get("NA_MMF_system_max")
    na_text = "" if na is None else f"{float(na):.2f}"
    return [
        bar,
        "Feasibility setup integrity check:",
        (
            "Illumination outside pupil power: "
            f"{_percent(properties.get('illumination_outside_pupil_power'))} % --> "
            f"{_passed(properties.get('illumination_pow_check_passed'))}"
        ),
        (
            "Modes outside aperture power: "
            f"{_percent(properties.get('mode_basis_power_outside_pupil'))} % --> "
            f"{_passed(properties.get('modes_pow_check_passed'))}"
        ),
        f"Illumination overlap support: {_passed(properties.get('illumination_overlap_support_passed'))}",
        f"Illumination coverage radius: {_coverage_length(properties.get('ill_coverage_rad_px_approx'), properties)}",
        f"Modes coverage radius: {_coverage_length(properties.get('modes_coverage_rad_px_approx'), properties)}",
        f"Setup feasible? {_passed(properties.get('setup_feasible'))}",
        f"This system support up to NA_MMF: {na_text}",
        bar,
    ]


def format_properties(properties: dict) -> str:
    """Text block shared by the log preamble and the widget property panel."""
    samples = properties.get("image_plane_samples")
    useful = properties.get("useful_slm_samples")
    waist_um = properties.get("beam_waist_slm_um")
    waist_mm = "" if waist_um is None else f"{float(waist_um) * 1e-3:g}"
    lines = [
        f"ENGINE MODE SELECTED: {properties.get('engine_mode')}",
        f"Method: {properties.get('method')}",
    ]
    basis = properties.get("mode_basis")
    if basis is not None:
        lines.append(f"Mode basis: {basis}")
    solver = properties.get("solver")
    if solver is not None:
        lines.append(f"Solver: {solver}")
    fiber = properties.get("fiber_type")
    if fiber is not None:
        lines.append(f"Fiber: {fiber}")
    lines.extend([
        f"SLM size = {properties.get('slm_size_um')} um",
        f"Artificial SLM size = {properties.get('artificial_slm_size_um')} um",
        f"Spatial resolution {properties.get('spatial_resolution_per_um')} um-1",
        f"Image plane samples {samples} x {samples}",
        f"Useful SLM samples {useful} x {useful}",
        f"Pixel size FFT {properties.get('pixel_size_fft_um')} um",
        f"MAX spectral distance +- {properties.get('max_spectral_distance_um')} um",
        f"Beam waist in the SLM --> {waist_mm} mm , Calculated via: {properties.get('beam_waist_mode')}",
        f"Forbiden area r < {properties.get('forbidden_radius_um')} um",
        f"Core radius {properties.get('core_radius_um')} um",
        f"Core diameter {properties.get('core_diameter_um')} um",
        f"Mask count {properties.get('maskcount')}",
        f"Number of modes {properties.get('number_of_modes')}",
        f"MODES RANGE: {properties.get('mode_range')}",
        f"GS ready: {properties.get('gs_ready')}",
    ])
    lines.extend(_feasibility_lines(properties))
    return "\n".join(lines)


def get_logger() -> logging.Logger:
    global _ready
    logger = logging.getLogger(_LOGGER_NAME)
    if _ready:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        path = log_dir() / logger_filename()
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError as exc:
        _ready = True
        print(f"GS log file is unavailable: {exc}", file=sys.stderr)
        return logger
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    _ready = True
    return logger


def log_info(message: str) -> None:
    get_logger().info(message)


def log_mask_result(message: str, passed: int) -> None:
    logger = get_logger()
    if int(passed) == 0:
        logger.info(message)
    else:
        logger.warning(message)


def log_run_preamble(properties: dict) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bar = "=" * 48
    log_info(f"\n{bar}\nGS run {stamp}\n{format_properties(properties)}\n{bar}")
