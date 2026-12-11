"""Write and reload the settings and masks of a GS run.

The engine is not imported here. ``save_library`` only reads attributes off
the object it is given, and ``settings_from_json`` returns the constructor
arguments for a new engine.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    from ..config import library_dir as _configured_library_dir
except ImportError:
    from config import library_dir as _configured_library_dir

try:
    from ..toolbox.setup import (
        DoubleClad,
        GS_mask_setup,
        GradedIndex,
        StepIndex,
        mode_basis_setup,
        optical_setup,
    )
except ImportError:
    from toolbox.setup import (
        DoubleClad,
        GS_mask_setup,
        GradedIndex,
        StepIndex,
        mode_basis_setup,
        optical_setup,
    )

_FIBER_TYPES = {
    "DoubleClad": DoubleClad,
    "GradedIndex": GradedIndex,
    "StepIndex": StepIndex,
}

_OPTICAL_KEYS = (
    "wavelength",
    "fin",
    "fout",
    "masksize",
    "slm_pixel_size",
    "smf_in_NA",
    "smf_in_diameter",
    "W0_slm",
    "pupil_um",
    "include_pupil",
)

_LEGACY_FIBRE_KEYS = (
    "MMF_mfd",
    "MMF_diameter",
    "MMF_mode_groups",
    "mode_basis",
)

_MASK_KEYS = (
    "num_masks",
    "convergence_metric",
    "goal_value",
    "convergence_check_interval",
    "min_core_coupling_SNR_dB",
    "min_annulus_coupling_SNR_dB",
    "downscale",
    "upsample",
    "MAX_iterations",
    "minium_efficiency",
    "filtering",
    "filtering_factor",
    "filtering_mask_radius_factor",
)

_MASK_ARRAYS = (
    "phase_masks",
    "efficiency",
    "iteration_convergence",
    "convergence_history",
    "efficiency_history",
    "D_core_coefs",
    "mask_passed",
    "basis_coupling_snr",
    "core_to_annulus_snr",
    "annulus_to_basis_snr",
    "dumping_field",
    "core_field",
    "annulus_field",
    "leaked_power",
)

_SETTINGS_NAME = "settings.json"
_MASKS_NAME = "masks.npz"


def save_library(engine, folder=None, label=None) -> Path:
    """Write ``settings.json`` and ``masks.npz`` into one library folder.

    ``folder`` is the parent directory. When it is omitted, fibre-mode runs go
    under ``%PROGRAMDATA%\\LAB\\algorithms\\GS\\modes_lib`` and field runs under
    ``field_lib`` (from ``config/appSettings.json``). The same settings always
    use the same folder name, so a later save overwrites that library.
    """
    label = _sanitize_label(label) if label else None
    parent = Path(folder) if folder is not None else _default_library_dir(engine.engine_mode)
    run_dir = parent / _folder_name(engine, label)
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = _settings_dict(engine, label)
    payload["meta"]["folder_name"] = run_dir.name
    (run_dir / _SETTINGS_NAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    arrays = {name: np.asarray(getattr(engine, name)) for name in _MASK_ARRAYS}
    pattern = getattr(engine, "_pattern_sequence_scan_array", None)
    if pattern is not None:
        arrays["pattern_sequence"] = np.asarray(pattern)
    np.savez(run_dir / _MASKS_NAME, **arrays)
    return run_dir


def settings_from_json(path):
    """Return ``(optical_setup, GS_mask_setup, mode_basis_setup, engine_mode, options)``."""
    settings_path = _as_file(path, _SETTINGS_NAME)
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    optical_payload = dict(payload["optical_setup"])
    mmf_payload = payload.get("mmf_setup")
    if mmf_payload is None:
        mmf_payload = {
            "method": "analytical",
            "basis_type": optical_payload.get("mode_basis", "LG"),
            "MMF_mfd": optical_payload.get("MMF_mfd"),
            "MMF_diameter": optical_payload.get("MMF_diameter"),
            "MMF_mode_groups": optical_payload.get("MMF_mode_groups"),
        }
    for key in _LEGACY_FIBRE_KEYS:
        optical_payload.pop(key, None)
    optical = optical_setup(**optical_payload)
    mask_payload = dict(payload["mask_setup"])
    if "min_core_coupling_SNR_dB" not in mask_payload and "min_coupling_SNR_dB" in mask_payload:
        mask_payload["min_core_coupling_SNR_dB"] = mask_payload.pop("min_coupling_SNR_dB")
    else:
        mask_payload.pop("min_coupling_SNR_dB", None)
    mask_payload.setdefault("min_annulus_coupling_SNR_dB", 15)
    mask = GS_mask_setup(**mask_payload)
    mmf = _mmf_from_dict(mmf_payload)
    options = {key: _restore_option(key, value) for key, value in payload.get("options", {}).items()}
    return optical, mask, mmf, payload["engine_mode"], options


def load_masks(path) -> dict:
    """Load ``masks.npz`` from a library folder or a direct file path."""
    masks_path = _as_file(path, _MASKS_NAME)
    with np.load(masks_path) as data:
        return {key: data[key] for key in data.files}


def _default_library_dir(engine_mode: str) -> Path:
    """``%PROGRAMDATA%/LAB/algorithms/GS/{modes_lib|field_lib}`` from appSettings."""
    return _configured_library_dir(engine_mode)


def _settings_dict(engine, label) -> dict:
    illumination = engine.illumination
    return {
        "label": label,
        "engine_mode": engine.engine_mode,
        "options": {key: _jsonable(value) for key, value in engine._options.items()},
        "optical_setup": _object_dict(engine.opticalsetup, _OPTICAL_KEYS),
        "mmf_setup": _mmf_dict(engine.mmfSetup),
        "mask_setup": _object_dict(engine.masksetup, _MASK_KEYS),
        "meta": {
            "maskcount": int(engine.maskcount),
            "w0_slm_um": _jsonable(illumination._calculated_W0),
            "illumination_mode": illumination.mode,
            "saved_at": datetime.now().strftime("%Y-%m-%d_%H%M%S"),
            "folder_name": None,
        },
    }


def _mmf_dict(mmf) -> dict:
    settings = mmf.settings
    if mmf.method == "analytical":
        return {
            "method": "analytical",
            "basis_type": settings.type,
            "MMF_mfd": _jsonable(settings.MMF_mfd),
            "MMF_diameter": _jsonable(settings.MMF_diameter),
            "MMF_mode_groups": _jsonable(settings.MMF_mode_groups),
        }
    return {
        "method": "numerical",
        "solver": settings.solver,
        "fiber_type": settings.fiber_type,
        "fiber": {key: _jsonable(value) for key, value in settings.fiber.get_init_properties().items()},
    }


def _mmf_from_dict(data) -> mode_basis_setup:
    data = dict(data)
    if data.get("method") == "numerical":
        fiber_type = data["fiber_type"]
        try:
            profile = _FIBER_TYPES[fiber_type]
        except KeyError:
            raise ValueError(f"Unsupported fiber type: {fiber_type}") from None
        fiber = profile(**data["fiber"])
        return mode_basis_setup(method="numerical", solver=data["solver"], fiber=fiber)
    return mode_basis_setup(
        method=data.get("method", "analytical"),
        basis_type=data["basis_type"],
        MMF_mfd=data.get("MMF_mfd"),
        MMF_diameter=data.get("MMF_diameter"),
        MMF_mode_groups=data.get("MMF_mode_groups"),
    )


def _object_dict(obj, keys) -> dict:
    return {key: _jsonable(getattr(obj, key)) for key in keys}


def _jsonable(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot store {type(value).__name__} in settings.json")


def _restore_option(key, value):
    if key == "mode_range" and isinstance(value, list):
        return tuple(value)
    return value


def _folder_name(engine, label) -> str:
    optical = engine.opticalsetup
    mask = engine.masksetup
    mmf = engine.mmfSetup
    prefix = "modes_lib" if engine.engine_mode == "fibremodes" else "field_lib"
    parts = [
        prefix,
        "fin", _fmt(optical.fin),
        "fout", _fmt(optical.fout),
        "wav", _fmt(optical.wavelength),
    ]
    if mmf.method == "numerical":
        parts.extend([
            "solver", _fmt(mmf.settings.solver),
            "fiber", _fmt(mmf.settings.fiber_type),
            "core", _fmt(mmf.settings.MMF_diameter),
            "num_masks", _fmt(engine.maskcount),
            "w0slm", _fmt(engine.illumination._calculated_W0),
        ])
    else:
        parts.extend([
            "MFD", _fmt(mmf.settings.MMF_mfd),
            "num_masks", _fmt(engine.maskcount),
            "w0slm", _fmt(engine.illumination._calculated_W0),
            "basis", _fmt(mmf.settings.mode_basis),
        ])
    parts.extend([
        "filtering", _fmt(bool(mask.filtering)),
        "mask_radius_factor", _fmt(mask.filtering_mask_radius_factor),
    ])
    name = "_".join(parts)
    if label:
        name = f"{label}_{name}"
    return name


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer():
            return str(int(number))
        return f"{number:.6g}"
    return str(value)


def _sanitize_label(label: str) -> str:
    cleaned = str(label).strip().replace(" ", "_")
    cleaned = re.sub(r'[\\/:*?"<>|]+', "", cleaned)
    if not cleaned:
        raise ValueError("label is empty after removing unsupported characters")
    return cleaned


def _as_file(path, filename: str) -> Path:
    path = Path(path)
    if path.is_dir():
        path = path / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
