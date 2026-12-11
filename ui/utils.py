"""Qt-free helpers for building a GS engine and reading a finished run."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fibremodes.solvers import DoubleClad, GradedIndex, StepIndex

from gs import GS, GS_mask_setup, load_masks, mode_basis_setup, optical_setup, settings_from_json

PASS_LABELS = {
    0: "passed",
    1: "overlap",
    2: "core/basis SNR",
    3: "overlap + core/basis",
    4: "basis/annulus SNR",
    5: "overlap + basis/annulus",
    6: "both SNR",
    7: "all",
}

# Vertical fail-line colors. Code 0 draws no line.
PASS_COLORS = {
    1: (255, 80, 80),
    2: (255, 150, 40),
    3: (230, 200, 50),
    4: (50, 200, 110),
    5: (170, 90, 255),
    6: (255, 70, 170),
    7: (0, 210, 210),
}

_RESULT_ARRAYS = (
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

OPTICAL_KEYS = (
    "wavelength",
    "fin",
    "fout",
    "masksize",
    "slm_pixel_size",
    "smf_in_NA",
    "smf_in_diameter",
)

DEFAULTS = {
    "engine_mode": "fibremodes",
    "mode_method": "analytical",
    "mode_basis": "LG",
    "solver": "radial",
    "fiber_type": "DoubleClad",
    "number_masks": 2,
    "full_catalog": True,
    "mode_range_start": 0,
    "mode_range_end": 20,
    "wavelength": 0.8435,
    "fin": 4.51,
    "fout": 18.0,
    "masksize": 512,
    "slm_pixel_size": 8.0,
    "MMF_mfd": 5.34,
    "MMF_diameter": 23.0,
    "MMF_mode_groups": 17,
    "core_diameter_um": 4.0,
    "clad1_diameter_um": 23.0,
    "r_max_um": 23.0,
    "n_core": 1.45841,
    "na": 0.13,
    "na_core": 0.13,
    "na_clad1": 0.2,
    "alpha": 2.0,
    "smf_in_NA": 0.1,
    "smf_in_diameter": 9.0,
    "W0_slm": 0.0,
    "goal_value": 0.99,
    "min_core_coupling_SNR_dB": 20.0,
    "min_annulus_coupling_SNR_dB": 15.0,
    "downscale": 1,
    "upsample": 0,
    "MAX_iterations": 300,
    "minium_efficiency": 0.1,
    "filtering": False,
    "filtering_factor": 2.0,
    "filtering_mask_radius_factor": 4.0,
}


def _or_default(value, fallback):
    return fallback if value is None else value


def _na_from_index(fiber) -> float:
    return float((fiber.n_core**2 - fiber.n_clad**2) ** 0.5)


def _numerical_form_fields(basis) -> dict:
    """Fibre radii are stored in metres. The form shows micrometres."""
    fiber = basis.fiber
    fields = {
        "mode_method": "numerical",
        "solver": basis.solver or DEFAULTS["solver"],
        "fiber_type": basis.fiber_type or DEFAULTS["fiber_type"],
        "core_diameter_um": float(fiber.core_radius) * 2e6,
        "r_max_um": float(fiber.r_max) * 1e6,
        "n_core": float(fiber.n_core),
    }
    if hasattr(fiber, "clad1_radius"):
        fields["clad1_diameter_um"] = float(fiber.clad1_radius) * 2e6
        if getattr(fiber, "na_core", None) is not None:
            fields["na_core"] = float(fiber.na_core)
        if getattr(fiber, "na_clad1", None) is not None:
            fields["na_clad1"] = float(fiber.na_clad1)
        return fields
    if getattr(fiber, "n_clad", None) is not None:
        fields["na"] = _na_from_index(fiber)
    if hasattr(fiber, "alpha"):
        fields["alpha"] = float(fiber.alpha)
    return fields


def _basis_form_fields(engine) -> dict:
    """Form values for the mode-basis editors.

    A numerical profile has no LG/HG fields. Those editors keep a numeric
    stand-in and ``custom`` so switching back to analytical does not present
    that fibre as an LG basis.
    """
    mmf = getattr(engine, "mmfSetup", None)
    basis = getattr(mmf, "settings", None)
    if getattr(mmf, "method", None) == "analytical" and basis is not None:
        name = basis.mode_basis if basis.mode_basis in ("LG", "HG", "custom") else "custom"
        return {
            "mode_method": "analytical",
            "mode_basis": name,
            "MMF_mfd": _or_default(basis.MMF_mfd, DEFAULTS["MMF_mfd"]),
            "MMF_diameter": _or_default(basis.MMF_diameter, DEFAULTS["MMF_diameter"]),
            "MMF_mode_groups": _or_default(basis.MMF_mode_groups, DEFAULTS["MMF_mode_groups"]),
        }
    diameter = getattr(basis, "MMF_diameter", None)
    fields = {
        "mode_basis": "custom",
        "MMF_mfd": DEFAULTS["MMF_mfd"],
        "MMF_diameter": _or_default(diameter, DEFAULTS["MMF_diameter"]),
        "MMF_mode_groups": DEFAULTS["MMF_mode_groups"],
    }
    if getattr(mmf, "method", None) == "numerical" and basis is not None and getattr(basis, "fiber", None) is not None:
        fields.update(_numerical_form_fields(basis))
    return fields


def _fiber_from_settings(settings: dict):
    """Build the fibre profile. Form lengths are micrometres; the profile uses metres."""
    wavelength_m = float(settings["wavelength"]) * 1e-6
    core_radius = float(settings["core_diameter_um"]) * 1e-6 / 2.0
    r_max = float(settings["r_max_um"]) * 1e-6
    n_core = float(settings["n_core"])
    fiber_type = settings.get("fiber_type") or DEFAULTS["fiber_type"]
    if fiber_type == "DoubleClad":
        return DoubleClad(
            core_radius=core_radius,
            clad1_radius=float(settings["clad1_diameter_um"]) * 1e-6 / 2.0,
            r_max=r_max,
            n_core=n_core,
            na_core=float(settings["na_core"]),
            na_clad1=float(settings["na_clad1"]),
            wavelength=wavelength_m,
        )
    if fiber_type == "GradedIndex":
        return GradedIndex(
            core_radius=core_radius,
            r_max=r_max,
            n_core=n_core,
            na=float(settings["na"]),
            alpha=float(settings["alpha"]),
            wavelength=wavelength_m,
        )
    return StepIndex(
        core_radius=core_radius,
        r_max=r_max,
        n_core=n_core,
        na=float(settings["na"]),
        wavelength=wavelength_m,
    )


def mode_basis_from_settings(settings: dict) -> mode_basis_setup:
    method = settings.get("mode_method") or "analytical"
    if method == "numerical":
        return mode_basis_setup(
            method="numerical",
            solver=settings.get("solver") or DEFAULTS["solver"],
            fiber=_fiber_from_settings(settings),
        )
    return mode_basis_setup(
        method="analytical",
        basis_type=settings["mode_basis"],
        MMF_mfd=float(settings["MMF_mfd"]),
        MMF_diameter=float(settings["MMF_diameter"]),
        MMF_mode_groups=int(settings["MMF_mode_groups"]),
    )


def settings_from_engine(engine) -> dict:
    optical = engine.opticalsetup
    mask = engine.masksetup
    mode_range = engine._options.get("mode_range")
    number_masks = engine._options.get("number_masks")
    if number_masks is None:
        number_masks = getattr(engine, "maskcount", None) or DEFAULTS["number_masks"]
    settings = dict(DEFAULTS)
    settings.update(_basis_form_fields(engine))
    settings.update(
        {
            "engine_mode": engine.engine_mode,
            "number_masks": int(number_masks),
            "full_catalog": mode_range is None,
            "mode_range_start": DEFAULTS["mode_range_start"] if not mode_range else int(mode_range[0]),
            "mode_range_end": DEFAULTS["mode_range_end"] if not mode_range else int(mode_range[1]),
            "W0_slm": 0.0 if optical.W0_slm is None else float(optical.W0_slm) * 1e-3,
            "goal_value": float(mask.goal_value),
            "min_core_coupling_SNR_dB": float(mask.min_core_coupling_SNR_dB),
            "min_annulus_coupling_SNR_dB": float(mask.min_annulus_coupling_SNR_dB),
            "downscale": int(mask.downscale),
            "upsample": int(mask.upsample),
            "MAX_iterations": int(mask.MAX_iterations),
            "minium_efficiency": float(mask.minium_efficiency),
            "filtering": bool(mask.filtering),
            "filtering_factor": float(mask.filtering_factor),
            "filtering_mask_radius_factor": float(mask.filtering_mask_radius_factor),
        }
    )
    for key in OPTICAL_KEYS:
        settings[key] = getattr(optical, key)
    # The engine stores focal lengths in um. The form shows mm.
    settings["fin"] = float(optical.fin) * 1e-3
    settings["fout"] = float(optical.fout) * 1e-3
    return settings


def build_engine(settings: dict) -> GS:
    """Build a new engine. Convergence is always overlap."""
    waist = settings.get("W0_slm")
    if waist is None or float(waist) == 0.0:
        waist = None
    else:
        waist = float(waist) * 1e3
    optical = optical_setup(
        wavelength=float(settings["wavelength"]),
        fin=float(settings["fin"]) * 1e3,
        fout=float(settings["fout"]) * 1e3,
        masksize=int(settings["masksize"]),
        slm_pixel_size=float(settings["slm_pixel_size"]),
        smf_in_NA=float(settings["smf_in_NA"]),
        smf_in_diameter=float(settings["smf_in_diameter"]),
        W0_slm=waist,
    )
    mmf = mode_basis_from_settings(settings)
    fields = settings["engine_mode"] == "fields"
    mask = GS_mask_setup(
        num_masks=int(settings["number_masks"]) if fields else None,
        convergence_metric="overlap",
        goal_value=float(settings["goal_value"]),
        convergence_check_interval=1,
        min_core_coupling_SNR_dB=float(settings["min_core_coupling_SNR_dB"]),
        min_annulus_coupling_SNR_dB=float(settings["min_annulus_coupling_SNR_dB"]),
        downscale=int(settings["downscale"]),
        upsample=int(settings["upsample"]),
        MAX_iterations=int(settings["MAX_iterations"]),
        minium_efficiency=float(settings["minium_efficiency"]),
        filtering=bool(settings["filtering"]),
        filtering_factor=float(settings["filtering_factor"]),
        filtering_mask_radius_factor=float(settings["filtering_mask_radius_factor"]),
    )
    if fields:
        return GS(optical, mask, mmf, engine_mode="fields", number_masks=int(settings["number_masks"]))
    mode_range = None
    if not settings.get("full_catalog", True):
        mode_range = (int(settings["mode_range_start"]), int(settings["mode_range_end"]))
    return GS(optical, mask, mmf, engine_mode="fibremodes", mode_range=mode_range)


def load_engine(path, upload_masks: bool = True):
    """Rebuild an engine from ``settings.json`` and, by default, copy ``masks.npz``.

    Returns ``(engine, results_restored)``. ``upload_masks=False`` leaves the fresh
    setup alone: no ``masks.npz`` read and no ``_pending_masks``. A custom basis is
    not in the JSON, so when masks are uploaded before the engine is ready the arrays
    wait on ``engine._pending_masks`` until ``set_mode_basis``.
    """
    optical, mask, mmf, engine_mode, options = settings_from_json(path)
    engine = GS(optical, mask, mmf, engine_mode, **options)
    if not upload_masks:
        return engine, False
    folder = Path(path)
    if folder.is_file():
        folder = folder.parent
    masks_file = folder / "masks.npz"
    if not masks_file.is_file():
        return engine, False
    arrays = load_masks(folder)
    if apply_saved_masks(engine, arrays):
        return engine, True
    engine._pending_masks = arrays
    return engine, False


def apply_saved_masks(engine, arrays: dict) -> bool:
    """Copy saved arrays onto ``engine`` where the shapes already match."""
    if not hasattr(engine, "phase_masks"):
        return False
    wrote_phase = False
    for name in _RESULT_ARRAYS:
        if name not in arrays or not hasattr(engine, name):
            continue
        source = np.asarray(arrays[name])
        destination = getattr(engine, name)
        if source.shape != np.shape(destination):
            continue
        destination[...] = source
        wrote_phase = wrote_phase or name == "phase_masks"
    return wrote_phase


def read_npz_array(path, key: str) -> np.ndarray:
    with np.load(path) as data:
        if key not in data.files:
            raise KeyError(f"{path} has no array '{key}'")
        return np.asarray(data[key])


def pass_label(code) -> str:
    code = int(code)
    return f"{code}: {PASS_LABELS.get(code, 'unknown')}"


def circle_xy(radius: float, count: int = 360):
    theta = np.linspace(0.0, 2.0 * np.pi, count)
    radius = float(radius)
    return radius * np.cos(theta), radius * np.sin(theta)


def slm_complex_field(illumination, phase) -> np.ndarray:
    """Illumination times ``exp(1j * phase)``, embedding a smaller phase into the grid."""
    carrier = np.asarray(illumination)
    phase = np.asarray(phase, dtype=np.float64)
    if carrier.shape == phase.shape:
        return carrier * np.exp(1j * phase)
    if phase.shape[0] > carrier.shape[0] or phase.shape[1] > carrier.shape[1]:
        raise ValueError(
            f"phase mask {phase.shape} is larger than the illumination {carrier.shape}"
        )
    plane = np.zeros(carrier.shape, dtype=np.float64)
    y = (carrier.shape[0] - phase.shape[0]) // 2
    x = (carrier.shape[1] - phase.shape[1]) // 2
    plane[y : y + phase.shape[0], x : x + phase.shape[1]] = phase
    return carrier * np.exp(1j * plane)


def fibre_plane(field_slm, pixel_um: float, radius_um: float, margin: float = 1.2):
    """FFT to the fibre face and crop to the forbidden radius plus a margin.

    Returns ``(crop, coords_um)``. ``coords_um`` are the sample centers of the crop.
    The sample at ``kx = ky = 0`` is the fftshift origin (index ``count // 2``),
    the same sample the mode grid uses, so that coordinate is exactly zero.
    """
    field = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(np.asarray(field_slm))))
    count = field.shape[0]
    pixel_um = float(pixel_um)
    half = min(count // 2, max(1, int(np.ceil(float(radius_um) * margin / pixel_um))))
    center = count // 2
    crop = field[center - half : center + half, center - half : center + half]
    coords = (np.arange(crop.shape[0]) - half) * pixel_um
    return crop, coords


def mask_histories(engine, index: int):
    """Convergence and efficiency up to and including the stored stop iteration."""
    stop = int(engine.iteration_convergence[index])
    last = engine.convergence_history.shape[1] - 1
    stop = max(0, min(stop, last))
    convergence = np.asarray(engine.convergence_history[index, : stop + 1], dtype=float)
    efficiency = np.asarray(engine.efficiency_history[index, : stop + 1], dtype=float)
    return convergence, efficiency


def _column(engine, name: str, count: int) -> np.ndarray:
    values = getattr(engine, name, None)
    if values is None:
        return np.zeros(count, dtype=float)
    return np.asarray(values[:count], dtype=float)


def looks_run(engine) -> bool:
    """True when a finished run has left something other than the allocated zeros."""
    for name in ("efficiency", "convergence_history", "iteration_convergence", "phase_masks"):
        values = getattr(engine, name, None)
        if values is not None and np.any(np.asarray(values)):
            return True
    return False


def summary_series(engine) -> dict:
    """Per-mask curves for the two main-widget plots."""
    count = int(getattr(engine, "maskcount", 0) or 0)
    stops = _column(engine, "iteration_convergence", count).astype(int)
    history = getattr(engine, "convergence_history", None)
    if history is None or count == 0:
        overlap = np.zeros(count, dtype=float)
    else:
        last = history.shape[1] - 1
        stops = np.clip(stops, 0, last)
        overlap = np.asarray(history[np.arange(count), stops], dtype=float)
    return {
        "x": np.arange(count),
        "efficiency": _column(engine, "efficiency", count),
        "overlap": overlap,
        "core_basis_snr": _column(engine, "basis_coupling_snr", count),
        "core_annulus_snr": _column(engine, "core_to_annulus_snr", count),
        "basis_annulus_snr": _column(engine, "annulus_to_basis_snr", count),
        "dumping_percent": _column(engine, "dumping_field", count) * 100.0,
        "core_percent": _column(engine, "core_field", count) * 100.0,
        "annulus_percent": _column(engine, "annulus_field", count) * 100.0,
        "leak_percent": _column(engine, "leaked_power", count) * 100.0,
        "passed": _column(engine, "mask_passed", count).astype(int),
    }
