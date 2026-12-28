"""Wannier90 post-processing, Fermi-surface diagnostics, and response kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qm_wannier.bands import (
        DEFAULT_COLOR_LIMITS,
        DEFAULT_COLORMAP,
        DEFAULT_ENERGY_LIMITS,
        DEFAULT_NUM_TICKS,
        BandPlotConfig,
        BandsError,
        BandStructureCalculator,
        BandStructurePlotter,
        BandStructureResult,
        HighSymmetryPoint,
        ResolvedKPath,
        build_kpath_mesh,
        compute_hr_bands_and_weights,
        diagonalize_hr_kpoints,
        normalize_kpoint_label,
        parse_kpath_spec,
        parse_wf_indices,
        read_band_dat,
        resolve_fermi_energy,
        resolve_kpath_with_seekpath,
        run_bands_workflow,
    )
    from qm_wannier.fermi2d import (
        DEFAULT_FERMI2D_GRID,
        Fermi2DCalculator,
        Fermi2DConfig,
        Fermi2DError,
        Fermi2DPlotter,
        Fermi2DResult,
        compute_bz_slice_polygon,
        compute_hr_bands_and_velocity,
        run_fermi2d_workflow,
    )
    from qm_wannier.io import (
        BOHR_TO_ANG,
        HARTREE_TO_EV,
        AtomSite,
        HRData,
        HRDatParseError,
        QMWannierIOError,
        SpinMetadata,
        SpinOrder,
        VaspData,
        VaspParseError,
        VaspParser,
        WinData,
        WinParseError,
        WinParser,
        WoutConflictError,
        WoutData,
        WoutParseError,
        WoutParser,
        add_verbosity_args,
        configure_logging,
        find_companion_win,
        find_wout_files,
        infer_spin_order_from_wout,
        read_fermi_from_file,
        read_hr_dat,
        read_wout,
        resolve_log_level,
        resolve_spin_metadata,
        verbosity_from_args,
    )

_IO_EXPORTS = {
    "BOHR_TO_ANG",
    "HARTREE_TO_EV",
    "AtomSite",
    "HRData",
    "HRDatParseError",
    "QMWannierIOError",
    "SpinMetadata",
    "SpinOrder",
    "VaspData",
    "VaspParseError",
    "VaspParser",
    "WinData",
    "WinParseError",
    "WinParser",
    "WoutConflictError",
    "WoutData",
    "WoutParseError",
    "WoutParser",
    "add_verbosity_args",
    "configure_logging",
    "find_companion_win",
    "find_wout_files",
    "infer_spin_order_from_wout",
    "read_fermi_from_file",
    "read_hr_dat",
    "read_wout",
    "resolve_log_level",
    "resolve_spin_metadata",
    "verbosity_from_args",
}

_BANDS_EXPORTS = {
    "DEFAULT_COLOR_LIMITS",
    "DEFAULT_COLORMAP",
    "DEFAULT_ENERGY_LIMITS",
    "DEFAULT_NUM_TICKS",
    "BandPlotConfig",
    "BandsError",
    "BandStructureCalculator",
    "BandStructurePlotter",
    "BandStructureResult",
    "HighSymmetryPoint",
    "ResolvedKPath",
    "build_kpath_mesh",
    "compute_hr_bands_and_weights",
    "diagonalize_hr_kpoints",
    "normalize_kpoint_label",
    "parse_kpath_spec",
    "parse_wf_indices",
    "read_band_dat",
    "resolve_fermi_energy",
    "resolve_kpath_with_seekpath",
    "run_bands_workflow",
}

_FERMI2D_EXPORTS = {
    "DEFAULT_FERMI2D_GRID",
    "Fermi2DCalculator",
    "Fermi2DConfig",
    "Fermi2DError",
    "Fermi2DPlotter",
    "Fermi2DResult",
    "compute_bz_slice_polygon",
    "compute_hr_bands_and_velocity",
    "run_fermi2d_workflow",
}

__all__ = sorted(_IO_EXPORTS | _BANDS_EXPORTS | _FERMI2D_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _IO_EXPORTS:
        from qm_wannier import io as _io

        return getattr(_io, name)
    if name in _BANDS_EXPORTS:
        from qm_wannier import bands as _bands

        return getattr(_bands, name)
    if name in _FERMI2D_EXPORTS:
        from qm_wannier import fermi2d as _fermi2d

        return getattr(_fermi2d, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
