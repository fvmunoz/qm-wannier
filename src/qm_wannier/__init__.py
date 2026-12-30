"""Wannier90 post-processing, Fermi-surface diagnostics, and response kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qm_wannier.bands import (
        DEFAULT_COLOR_LIMITS,
        DEFAULT_COLORMAP,
        DEFAULT_ENERGY_LIMITS,
        DEFAULT_NUM_TICKS,
        MEMORY_WARN_THRESHOLD_BYTES,
        BandPlotConfig,
        BandsError,
        BandStructureCalculator,
        BandStructurePlotter,
        BandStructureResult,
        BandsWorkflow,
        HighSymmetryPoint,
        ResolvedKPath,
        build_kpath_mesh,
        compute_hr_bands_and_weights,
        compute_weights_from_eigenvectors,
        diagonalize_hr_kpoints,
        log_result_memory_estimate,
        normalize_kpoint_label,
        parse_kpath_spec,
        parse_wf_indices,
        read_band_dat,
        resolve_fermi_energy,
        resolve_kpath_with_seekpath,
        run_bands_workflow,
        solve_hr_kpoints,
    )
    from qm_wannier.cli import (
        ParsedCLIArgs,
        build_arg_parser,
        load_calculation_inputs,
        parse_cli_args,
    )
    from qm_wannier.fermi2d import (
        DEFAULT_FERMI2D_GRID,
        Fermi2DCalculator,
        Fermi2DConfig,
        Fermi2DError,
        Fermi2DPlotter,
        Fermi2DResult,
        Fermi2DWorkflow,
        compute_bz_slice_polygon,
        compute_hr_bands_and_velocity,
        compute_velocity_from_eigenvectors,
        run_fermi2d_workflow,
        solve_hr_bands_and_velocity,
    )
    from qm_wannier.fermi3d import (
        DEFAULT_AZIM,
        DEFAULT_ELEV,
        DEFAULT_FERMI3D_GRID,
        DEFAULT_SHELL_FERMI_TOL,
        DEFAULT_SHELL_WINDOW,
        SHELL_FORMAT_VERSION,
        BZPolyhedron3D,
        Fermi3DCalculator,
        Fermi3DConfig,
        Fermi3DError,
        Fermi3DPlotter,
        Fermi3DResult,
        Fermi3DShell,
        Fermi3DWorkflow,
        FermiSurfaceMesh,
        compute_bz_polyhedron,
        extract_isosurface_mesh,
        extract_shell_isosurface_mesh,
        load_fermi3d_shell,
        read_bxsf,
        refine_fermi3d_shell,
        run_fermi3d_workflow,
        save_fermi3d_shell,
        validate_bxsf_consistency,
        write_bxsf,
    )
    from qm_wannier.response import (
        DEFAULT_LINDHARD_ETA,
        DEFAULT_LINDHARD_SMEARING,
        DEFAULT_NESTING_SMEARING,
        DEFAULT_NESTING_WEIGHTING,
        DEFAULT_RESPONSE2D_QGRID,
        KB_EV_PER_K,
        Lindhard1DWorkflow,
        Lindhard2DWorkflow,
        Nesting1DWorkflow,
        Nesting2DWorkflow,
        NestingWeighting,
        Response1DConfig,
        Response1DResult,
        Response1DWorkflow,
        Response2DConfig,
        Response2DPlotter,
        Response2DResult,
        Response2DWorkflow,
        ResponseError,
        ResponseMode,
        compute_lindhard_1d,
        compute_nesting_1d,
        compute_nesting_from_shell,
        compute_nesting_grid_from_shell,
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
        render_workflow_script,
        resolve_log_level,
        resolve_script_output_path,
        resolve_spin_metadata,
        verbosity_from_args,
        write_workflow_script,
    )
    from qm_wannier.symmetry import (
        DEFAULT_SYM_EIG_TOL,
        DEFAULT_SYMPREC,
        DEFAULT_TR_BASIS_TOL,
        DEFAULT_TR_EIG_TOL,
        OP_IDENTITY,
        OP_TIME_REVERSAL,
        CrystalSymmetryOp,
        Symmetry,
        SymmetryError,
        TRDetectionResult,
        detect_time_reversal,
    )
    from qm_wannier.volumetric import (
        ANG_TO_BOHR,
        AtomMode,
        CubeData,
        CubeUnits,
        CubeWriter,
        GridAtom,
        SupercellAtomExpander,
        ValueMode,
        VolumetricError,
        XsfData,
        XsfReader,
        XsfToCubeConverter,
        atomic_number_to_element,
        element_to_atomic_number,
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
    "render_workflow_script",
    "resolve_log_level",
    "resolve_script_output_path",
    "resolve_spin_metadata",
    "verbosity_from_args",
    "write_workflow_script",
}

_BANDS_EXPORTS = {
    "DEFAULT_COLOR_LIMITS",
    "DEFAULT_COLORMAP",
    "DEFAULT_ENERGY_LIMITS",
    "DEFAULT_NUM_TICKS",
    "MEMORY_WARN_THRESHOLD_BYTES",
    "BandPlotConfig",
    "BandsError",
    "BandStructureCalculator",
    "BandStructurePlotter",
    "BandStructureResult",
    "BandsWorkflow",
    "HighSymmetryPoint",
    "ResolvedKPath",
    "build_kpath_mesh",
    "compute_hr_bands_and_weights",
    "compute_weights_from_eigenvectors",
    "diagonalize_hr_kpoints",
    "log_result_memory_estimate",
    "normalize_kpoint_label",
    "parse_kpath_spec",
    "parse_wf_indices",
    "read_band_dat",
    "resolve_fermi_energy",
    "resolve_kpath_with_seekpath",
    "run_bands_workflow",
    "solve_hr_kpoints",
}

_FERMI2D_EXPORTS = {
    "DEFAULT_FERMI2D_GRID",
    "Fermi2DCalculator",
    "Fermi2DConfig",
    "Fermi2DError",
    "Fermi2DPlotter",
    "Fermi2DResult",
    "Fermi2DWorkflow",
    "compute_bz_slice_polygon",
    "compute_hr_bands_and_velocity",
    "compute_velocity_from_eigenvectors",
    "run_fermi2d_workflow",
    "solve_hr_bands_and_velocity",
}

_FERMI3D_EXPORTS = {
    "DEFAULT_AZIM",
    "DEFAULT_ELEV",
    "DEFAULT_FERMI3D_GRID",
    "DEFAULT_SHELL_FERMI_TOL",
    "DEFAULT_SHELL_WINDOW",
    "SHELL_FORMAT_VERSION",
    "BZPolyhedron3D",
    "Fermi3DCalculator",
    "Fermi3DConfig",
    "Fermi3DError",
    "Fermi3DPlotter",
    "Fermi3DResult",
    "Fermi3DShell",
    "Fermi3DWorkflow",
    "FermiSurfaceMesh",
    "compute_bz_polyhedron",
    "extract_isosurface_mesh",
    "extract_shell_isosurface_mesh",
    "load_fermi3d_shell",
    "read_bxsf",
    "refine_fermi3d_shell",
    "run_fermi3d_workflow",
    "save_fermi3d_shell",
    "validate_bxsf_consistency",
    "write_bxsf",
}

_RESPONSE_EXPORTS = {
    "DEFAULT_LINDHARD_ETA",
    "DEFAULT_LINDHARD_SMEARING",
    "DEFAULT_NESTING_SMEARING",
    "DEFAULT_NESTING_WEIGHTING",
    "DEFAULT_RESPONSE2D_QGRID",
    "KB_EV_PER_K",
    "Lindhard1DWorkflow",
    "Lindhard2DWorkflow",
    "Nesting1DWorkflow",
    "Nesting2DWorkflow",
    "NestingWeighting",
    "Response1DConfig",
    "Response1DResult",
    "Response1DWorkflow",
    "Response2DConfig",
    "Response2DPlotter",
    "Response2DResult",
    "Response2DWorkflow",
    "ResponseError",
    "ResponseMode",
    "compute_lindhard_1d",
    "compute_nesting_1d",
    "compute_nesting_from_shell",
    "compute_nesting_grid_from_shell",
}

_CLI_EXPORTS = {
    "ParsedCLIArgs",
    "build_arg_parser",
    "load_calculation_inputs",
    "parse_cli_args",
}

_SYMMETRY_EXPORTS = {
    "DEFAULT_SYM_EIG_TOL",
    "DEFAULT_SYMPREC",
    "DEFAULT_TR_BASIS_TOL",
    "DEFAULT_TR_EIG_TOL",
    "OP_IDENTITY",
    "OP_TIME_REVERSAL",
    "CrystalSymmetryOp",
    "Symmetry",
    "SymmetryError",
    "TRDetectionResult",
    "detect_time_reversal",
}

_VOLUMETRIC_EXPORTS = {
    "ANG_TO_BOHR",
    "AtomMode",
    "CubeData",
    "CubeUnits",
    "CubeWriter",
    "GridAtom",
    "SupercellAtomExpander",
    "ValueMode",
    "VolumetricError",
    "XsfData",
    "XsfReader",
    "XsfToCubeConverter",
    "atomic_number_to_element",
    "element_to_atomic_number",
}

__all__ = sorted(
    _IO_EXPORTS
    | _BANDS_EXPORTS
    | _FERMI2D_EXPORTS
    | _FERMI3D_EXPORTS
    | _RESPONSE_EXPORTS
    | _CLI_EXPORTS
    | _SYMMETRY_EXPORTS
    | _VOLUMETRIC_EXPORTS
)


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
    if name in _FERMI3D_EXPORTS:
        from qm_wannier import fermi3d as _fermi3d

        return getattr(_fermi3d, name)
    if name in _RESPONSE_EXPORTS:
        from qm_wannier import response as _resp

        return getattr(_resp, name)
    if name in _CLI_EXPORTS:
        from qm_wannier import cli as _cli

        return getattr(_cli, name)
    if name in _SYMMETRY_EXPORTS:
        from qm_wannier import symmetry as _sym

        return getattr(_sym, name)
    if name in _VOLUMETRIC_EXPORTS:
        from qm_wannier import volumetric as _vol

        return getattr(_vol, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
