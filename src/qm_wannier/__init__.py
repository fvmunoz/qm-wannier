"""Wannier90 post-processing, Fermi-surface diagnostics, and response kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qm_wannier.bands import (
        BandPlotConfig,
        BandsError,
        BandStructureCalculator,
        BandStructurePlotter,
        parse_kpath_spec,
        read_band_dat,
        run_bands_workflow,
    )
    from qm_wannier.io import (
        BOHR_TO_ANG,
        HARTREE_TO_EV,
        AtomSite,
        HRData,
        HRDatParseError,
        QMWannierIOError,
        WoutConflictError,
        WoutData,
        WoutParseError,
        WoutParser,
        add_verbosity_args,
        configure_logging,
        find_wout_files,
        read_hr_dat,
        read_wout,
        resolve_log_level,
        verbosity_from_args,
    )

_IO_EXPORTS = {
    "BOHR_TO_ANG",
    "HARTREE_TO_EV",
    "AtomSite",
    "HRData",
    "HRDatParseError",
    "QMWannierIOError",
    "WoutConflictError",
    "WoutData",
    "WoutParseError",
    "WoutParser",
    "add_verbosity_args",
    "configure_logging",
    "find_wout_files",
    "read_hr_dat",
    "read_wout",
    "resolve_log_level",
    "verbosity_from_args",
}

_BANDS_EXPORTS = {
    "BandPlotConfig",
    "BandsError",
    "BandStructureCalculator",
    "BandStructurePlotter",
    "parse_kpath_spec",
    "read_band_dat",
    "run_bands_workflow",
}

__all__ = sorted(_IO_EXPORTS | _BANDS_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _IO_EXPORTS:
        from qm_wannier import io as _io

        return getattr(_io, name)
    if name in _BANDS_EXPORTS:
        from qm_wannier import bands as _bands

        return getattr(_bands, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
