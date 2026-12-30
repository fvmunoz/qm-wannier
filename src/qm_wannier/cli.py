"""Command-line argument parsing, validation, and config builders for ``qm-wannier``.

Keeping all ``argparse`` boilerplate and CLI-level normalization in this module
lets :file:`bin/qm-wannier` stay concise and readable as a high-level workflow
script illustrating how to call ``qm_wannier`` as a library.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from qm_wannier.bands import BandPlotConfig
from qm_wannier.fermi2d import (
    DEFAULT_FERMI2D_GRID,
    Fermi2DConfig,
    Fermi2DError,
    FixedAxis,
)
from qm_wannier.fermi3d import (
    DEFAULT_FERMI3D_GRID,
    DEFAULT_SHELL_WINDOW,
    Fermi3DConfig,
    Fermi3DError,
)
from qm_wannier.response import (
    DEFAULT_LINDHARD_ETA,
    DEFAULT_LINDHARD_SMEARING,
    DEFAULT_NESTING_SMEARING,
    DEFAULT_NESTING_WEIGHTING,
    DEFAULT_RESPONSE2D_QGRID,
    KB_EV_PER_K,
    NestingWeighting,
    Response1DConfig,
    Response2DConfig,
    ResponseError,
    ResponseMode,
)
from qm_wannier.io import (
    QMWannierIOError,
    SpinMetadata,
    SpinOrder,
    VaspData,
    VaspParser,
    WinData,
    WinParser,
    WoutData,
    WoutParser,
    add_verbosity_args,
    configure_logging,
    find_companion_win,
    resolve_spin_metadata,
    verbosity_from_args,
)


@dataclass(frozen=True)
class ParsedCLIArgs:
    """Normalized arguments returned by :func:`parse_cli_args`."""

    # Global / shared options
    command: str | None
    wout: Path | None
    strict: bool
    verbosity: int
    spinors_override: bool | None
    spin_order: SpinOrder | None
    no_code: bool = False

    # Shared plotting / workflow options (bands & fermi2D)
    hr: Path | None = None
    fermi_raw: str | None = None
    wf: list[str] | None = None
    colormap: str | None = None
    color_limits: tuple[float, float] | None = None
    savefig: Path | None = None
    divide_by_degeneracy: bool = True

    # `bands`-specific options
    band_dat: Path | None = None
    kpath_raw: str | None = None
    energy_limits: tuple[float, float] | None = None
    num_ticks: int | None = None

    # `fermi2D`-specific options
    fixed_axis: FixedAxis = "kz"
    fixed_value: float = 0.0
    gamma_centered: bool = False
    bz: bool = False
    grid: tuple[int, int] = DEFAULT_FERMI2D_GRID
    fermi_velocity: bool = False

    # `fermi3D`-specific options
    input_bxsf: Path | None = None
    input_fs: Path | None = None
    out_fs: Path | None = None
    grid3d: tuple[int, int, int] = DEFAULT_FERMI3D_GRID
    grid3d_explicit: bool = False
    refine: tuple[int, int, int] = (0, 0, 0)
    shell_window: float | None = DEFAULT_SHELL_WINDOW
    elev: float | None = None
    azim: float | None = None
    bxsf: Path | None = None
    all_bands: bool = False
    no_plot: bool = False
    tr_symm: bool | None = None
    use_sym: bool = True

    # `nesting1D` / `lindhard1D` / `nesting2D` / `lindhard2D`-specific options
    smearing: float | None = None
    eta: float = DEFAULT_LINDHARD_ETA
    energy_window: float | None = None
    y_limits: tuple[float, float] | None = None
    qgrid: tuple[int, int] = DEFAULT_RESPONSE2D_QGRID
    vmax: float | None = None
    weighting: NestingWeighting = DEFAULT_NESTING_WEIGHTING


# ---------------------------------------------------------------------------
# Argument parser builders
# ---------------------------------------------------------------------------


def _add_shared_args(
    parser: argparse.ArgumentParser,
    *,
    suppress_default: bool = False,
) -> None:
    """Add ``--wout``, ``--strict``, spinor overrides, and verbosity flags."""
    wout_kwargs: dict[str, object] = {
        "nargs": "?",
        "const": Path("."),
        "type": Path,
        "default": argparse.SUPPRESS if suppress_default else None,
        "help": (
            "Path to a Wannier90 .wout file or directory to smart-search "
            "(defaults to './' when omitted)."
        ),
    }
    strict_kwargs: dict[str, object] = {
        "action": "store_true",
        "help": "Fail immediately on Stage-1/Stage-2 .wout parse mismatches.",
    }
    no_code_kwargs: dict[str, object] = {
        "action": "store_true",
        "dest": "no_code",
        "help": "Do not auto-generate a reusable Python script (script.py) in the current directory.",
    }
    if suppress_default:
        strict_kwargs["default"] = argparse.SUPPRESS
        no_code_kwargs["default"] = argparse.SUPPRESS
    parser.add_argument("--wout", **wout_kwargs)  # type: ignore[arg-type]
    parser.add_argument("--strict", **strict_kwargs)  # type: ignore[arg-type]
    parser.add_argument("--no-code", **no_code_kwargs)  # type: ignore[arg-type]

    spin_group = parser.add_mutually_exclusive_group()
    spinors_kwargs: dict[str, object] = {
        "action": "store_true",
        "dest": "spinors_override",
        "help": "Force spinor (SOC) mode instead of auto-detecting from .win / OUTCAR / .wout.",
    }
    no_spinors_kwargs: dict[str, object] = {
        "action": "store_false",
        "dest": "spinors_override",
        "help": "Force non-spinor mode instead of auto-detecting.",
    }
    order_kwargs: dict[str, object] = {
        "choices": ("interleaved", "blocked"),
        "default": argparse.SUPPRESS if suppress_default else None,
        "dest": "spin_order",
        "help": "Spinor basis ordering when spinors are active (default: interleaved).",
    }
    if suppress_default:
        spinors_kwargs["default"] = argparse.SUPPRESS
        no_spinors_kwargs["default"] = argparse.SUPPRESS
    else:
        spinors_kwargs["default"] = None
    spin_group.add_argument("--spinors", **spinors_kwargs)  # type: ignore[arg-type]
    spin_group.add_argument("--no-spinors", **no_spinors_kwargs)  # type: ignore[arg-type]
    parser.add_argument("--spin-order", **order_kwargs)  # type: ignore[arg-type]

    add_verbosity_args(parser, suppress_default=suppress_default)


def _add_fermi_and_plot_args(
    parser: argparse.ArgumentParser,
    *,
    cmap_help: str,
    clim_help: str,
    savefig_help: str,
) -> None:
    """Add common Fermi-level, colormap, color-limit, savefig, and degeneracy flags."""
    parser.add_argument(
        "-f",
        "--fermi",
        "--fermi-energy",
        type=str,
        default=None,
        metavar="EF_OR_FILE",
        dest="fermi_energy",
        help=(
            "Fermi energy in eV (float) or path to a Wannier90 .win / VASP OUTCAR file. "
            "If omitted or absent in the file, falls back to .wout or warns and uses 0.0 eV."
        ),
    )
    parser.add_argument(
        "--cmap",
        "--colormap",
        type=str,
        default=None,
        dest="colormap",
        help=cmap_help,
    )
    parser.add_argument(
        "--clim",
        nargs=2,
        type=float,
        metavar=("CMIN", "CMAX"),
        default=None,
        dest="color_limits",
        help=clim_help,
    )
    parser.add_argument(
        "--savefig",
        type=Path,
        default=None,
        metavar="FILE",
        help=savefig_help,
    )
    parser.add_argument(
        "--no-degeneracy-division",
        action="store_true",
        help="Keep raw H(R) values in read_hr_dat instead of dividing by g(R).",
    )


def _add_bands_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``bands`` subcommand on ``subparsers``."""
    bands_parser = subparsers.add_parser(
        "bands",
        help="Calculate and/or plot electronic band structures.",
        description=(
            "Plot electronic band structures from a Wannier90 _hr.dat Hamiltonian "
            "or a precomputed _band.dat file."
        ),
    )
    source_group = bands_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--hr",
        type=Path,
        default=None,
        help="Path to Wannier90 seedname_hr.dat file (requires --kpath).",
    )
    source_group.add_argument(
        "--band-dat",
        type=Path,
        default=None,
        dest="band_dat",
        help="Path to Wannier90 seedname_band.dat file (must not be combined with --kpath).",
    )
    bands_parser.add_argument(
        "-e",
        "--elim",
        "--energy-limits",
        nargs=2,
        type=float,
        metavar=("EMIN", "EMAX"),
        default=None,
        dest="energy_limits",
        help="Energy window limits in eV (two floats: EMIN EMAX; default: -4 4).",
    )
    bands_parser.add_argument(
        "-k",
        "--kpath",
        nargs="+",
        type=str,
        default=None,
        metavar="SEG",
        help=(
            "High-symmetry k-point path, e.g. G-X-L, 'Gamma-X-M', "
            "or 'G-X-M G-Y-N' (required with --hr; forbidden with --band-dat)."
        ),
    )
    bands_parser.add_argument(
        "--nticks",
        "--num-ticks",
        type=int,
        default=None,
        dest="num_ticks",
        help="Number of k-point subdivisions along the reference leg (default: 50).",
    )
    bands_parser.add_argument(
        "--wf",
        nargs="+",
        type=str,
        default=None,
        metavar="IDX",
        help=(
            "1-based Wannier function indices for color-weighted band plotting "
            "(e.g. '--wf 1 2 12', '--wf 1,2,12', or '--wf 1-6'). Uses simplePlot when omitted."
        ),
    )
    _add_fermi_and_plot_args(
        bands_parser,
        cmap_help="Matplotlib colormap name for --wf weighted band plots (default: viridis).",
        clim_help="Colorbar saturation limits (two floats: CMIN CMAX; default: 0 1).",
        savefig_help="Save the band-structure figure to FILE instead of displaying it.",
    )
    _add_shared_args(bands_parser, suppress_default=True)


def _add_fermi2d_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``fermi2D`` subcommand on ``subparsers``."""
    fermi2d_parser = subparsers.add_parser(
        "fermi2D",
        help="Calculate and plot 2D Fermi-surface cross-sections.",
        description=(
            "Plot 2D Fermi-surface cuts (plain, Wannier-weighted, or velocity-colored) "
            "on a fixed kx, ky, or kz fractional plane (defaults to kz=0)."
        ),
    )
    fermi2d_parser.add_argument(
        "--hr",
        type=Path,
        required=True,
        help="Path to Wannier90 seedname_hr.dat file.",
    )
    plane_group = fermi2d_parser.add_mutually_exclusive_group(required=False)
    plane_group.add_argument(
        "--kx",
        type=float,
        default=None,
        help="Fix fractional kx plane (kx, ky, kz).",
    )
    plane_group.add_argument(
        "--ky",
        type=float,
        default=None,
        help="Fix fractional ky plane (kx, ky, kz).",
    )
    plane_group.add_argument(
        "--kz",
        type=float,
        default=None,
        help="Fix fractional kz plane (kx, ky, kz). Default when none given: --kz 0.0.",
    )
    fermi2d_parser.add_argument(
        "--gamma",
        action="store_true",
        help="Center the 2D plot around Gamma ([-0.5, 0.5] x [-0.5, 0.5] instead of [0, 1] x [0, 1]).",
    )
    fermi2d_parser.add_argument(
        "--bz",
        action="store_true",
        help="Plot a cross-section clipped to the exact 1st Brillouin zone polygon (in Ang^-1).",
    )
    fermi2d_parser.add_argument(
        "--nk",
        "--grid",
        nargs="+",
        type=int,
        default=None,
        dest="grid",
        metavar="N",
        help=(
            f"2D k-mesh resolution: one int N (N x N) or two ints NX NY "
            f"(default: {DEFAULT_FERMI2D_GRID[0]} x {DEFAULT_FERMI2D_GRID[1]})."
        ),
    )
    color_mode_group = fermi2d_parser.add_mutually_exclusive_group(required=False)
    color_mode_group.add_argument(
        "--wf",
        nargs="+",
        type=str,
        default=None,
        metavar="IDX",
        help=(
            "1-based Wannier function indices for color-weighted Fermi-surface plotting "
            "(e.g. '--wf 1 2 12', '--wf 1,2,12', or '--wf 1-6'). Mutually exclusive with --velocity."
        ),
    )
    color_mode_group.add_argument(
        "--velocity",
        "--fermi-velocity",
        action="store_true",
        dest="fermi_velocity",
        help=(
            "Color the 2D Fermi surface by the energy gradient magnitude |grad_k E| "
            "(in eV*Ang, exact for non-orthogonal lattices). Mutually exclusive with --wf."
        ),
    )
    _add_fermi_and_plot_args(
        fermi2d_parser,
        cmap_help="Matplotlib colormap name for --wf or --velocity plots (default: viridis).",
        clim_help="Colorbar saturation limits (two floats: CMIN CMAX; default: 0 1 for --wf, auto for --velocity).",
        savefig_help="Save the 2D Fermi-surface figure to FILE instead of displaying it.",
    )
    _add_shared_args(fermi2d_parser, suppress_default=True)


def _add_fermi3d_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``fermi3D`` subcommand on ``subparsers``."""
    fermi3d_parser = subparsers.add_parser(
        "fermi3D",
        help="Calculate, export (.bxsf), and plot 3D Fermi surfaces.",
        description=(
            "Compute 3D Fermi surfaces via exact diagonalization on a uniform "
            "3D k-grid, optionally export to XCrySDen .bxsf, and render with Matplotlib 3D."
        ),
    )
    fermi3d_parser.add_argument(
        "--hr",
        type=Path,
        default=None,
        help="Path to Wannier90 seedname_hr.dat file (may be combined with --in-bxsf for consistency checks / --refine).",
    )
    fermi3d_parser.add_argument(
        "--in-bxsf",
        "--input-bxsf",
        type=Path,
        default=None,
        dest="input_bxsf",
        metavar="FILE",
        help="Load a precomputed XCrySDen/Wannier90 .bxsf file (verified against --hr / --nk / .wout when also supplied).",
    )
    fermi3d_parser.add_argument(
        "--in-fs",
        "--input-fs",
        type=Path,
        default=None,
        dest="input_fs",
        metavar="FILE",
        help=(
            "Load a saved sparse refined Fermi3DShell (.npz) file instead of diagonalizing H(k). "
            "Requires a matching Fermi energy (-f or .wout) and passes physical system consistency checks."
        ),
    )
    fermi3d_parser.add_argument(
        "--nk",
        "--grid",
        nargs="+",
        type=int,
        default=None,
        dest="grid3d",
        metavar="N",
        help=(
            f"3D coarse k-mesh resolution: one int N (N x N x N) or three ints NX NY NZ "
            f"(default: {DEFAULT_FERMI3D_GRID[0]} x {DEFAULT_FERMI3D_GRID[1]} x {DEFAULT_FERMI3D_GRID[2]})."
        ),
    )
    fermi3d_parser.add_argument(
        "--refine",
        nargs="+",
        type=int,
        default=[0],
        dest="refine",
        metavar="N",
        help=(
            "Sparse active-voxel refinement factor around E_F: 0 disables refinement (default), "
            "1 builds a sparse voxel shell at the coarse grid resolution, and N > 1 (or SX SY SZ) "
            "subdivides only active voxels around E_F."
        ),
    )
    fermi3d_parser.add_argument(
        "--shell-window",
        type=float,
        default=DEFAULT_SHELL_WINDOW,
        dest="shell_window",
        help=(
            "Energy half-window in eV around E_F used to select active coarse voxels when "
            "--refine >= 1 (default: auto = strictly crossing voxels + local coarse-grid "
            "band-curvature margin; specify a float to override explicitly)."
        ),
    )
    fermi3d_parser.add_argument(
        "--gamma",
        action="store_true",
        help="Center the fractional 3D box around Gamma ([-0.5, 0.5]^3 instead of [0, 1]^3).",
    )
    fermi3d_parser.add_argument(
        "--bz",
        action="store_true",
        help="Clip and plot the 3D Fermi surface inside the exact 1st Brillouin zone (in Ang^-1).",
    )
    color_mode_group = fermi3d_parser.add_mutually_exclusive_group(required=False)
    color_mode_group.add_argument(
        "--wf",
        nargs="+",
        type=str,
        default=None,
        metavar="IDX",
        help=(
            "1-based Wannier function indices for color-weighted 3D Fermi-surface plotting "
            "(e.g. '--wf 1 2 12', '--wf 1,2,12', or '--wf 1-6'). Mutually exclusive with --velocity."
        ),
    )
    color_mode_group.add_argument(
        "--velocity",
        "--fermi-velocity",
        action="store_true",
        dest="fermi_velocity",
        help=(
            "Color the 3D Fermi surface by |grad_k E| (in eV*Ang, exact for non-orthogonal lattices). "
            "Mutually exclusive with --wf."
        ),
    )
    fermi3d_parser.add_argument(
        "--elev",
        type=float,
        default=None,
        help="3D camera elevation angle in degrees for Axes3D.view_init (default: 30.0).",
    )
    fermi3d_parser.add_argument(
        "--azim",
        type=float,
        default=None,
        help="3D camera azimuth angle in degrees for Axes3D.view_init (default: -60.0).",
    )
    fermi3d_parser.add_argument(
        "--bxsf",
        type=Path,
        default=None,
        metavar="FILE",
        help="Export the coarse 3D band grid to an XCrySDen / Wannier90 .bxsf file.",
    )
    fermi3d_parser.add_argument(
        "--out-fs",
        "--save-fs",
        type=Path,
        default=None,
        dest="out_fs",
        metavar="FILE",
        help="Save the sparse refined Fermi3DShell (--refine >= 1) to a compressed .npz file.",
    )
    fermi3d_parser.add_argument(
        "--all-bands",
        action="store_true",
        dest="all_bands",
        help="Write all num_wann bands to --bxsf instead of only bands crossing E_F.",
    )
    fermi3d_parser.add_argument(
        "--no-plot",
        action="store_true",
        dest="no_plot",
        help="Skip Matplotlib 3D plotting (useful when only exporting --bxsf on dense grids).",
    )
    tr_group = fermi3d_parser.add_mutually_exclusive_group(required=False)
    tr_group.add_argument(
        "--tr-symm",
        "--tr_symm",
        action="store_true",
        dest="tr_symm",
        default=None,
        help=(
            "Force time-reversal symmetry k-grid reduction (by default TRS is auto-detected "
            "from _hr.dat and falls back to --no-tr-symm if absent)."
        ),
    )
    tr_group.add_argument(
        "--no-tr-symm",
        "--no_tr_symm",
        action="store_false",
        dest="tr_symm",
        help="Disable time-reversal symmetry reduction and diagonalize the full 3D k-grid.",
    )
    fermi3d_parser.add_argument(
        "--no-sym",
        "--no_sym",
        action="store_true",
        dest="no_sym",
        help=(
            "Disable crystal space-group symmetries (rotations, mirrors, inversion). "
            "Time-reversal symmetry remains controlled independently by --tr-symm / --no-tr-symm."
        ),
    )
    _add_fermi_and_plot_args(
        fermi3d_parser,
        cmap_help="Matplotlib colormap name for --wf or --velocity 3D plots (default: viridis).",
        clim_help="Colorbar saturation limits (two floats: CMIN CMAX; default: 0 1 for --wf, auto for --velocity).",
        savefig_help="Save the 3D Fermi-surface figure to FILE instead of displaying it.",
    )
    _add_shared_args(fermi3d_parser, suppress_default=True)


def _add_response1d_subparser(
    subparsers: argparse._SubParsersAction,
    *,
    command: str,
    mode: ResponseMode,
) -> None:
    """Register ``nesting1D`` or ``lindhard1D`` subcommand on ``subparsers``."""
    is_nesting = mode == "nesting"
    title = (
        "Bare Fermi-surface nesting function xi(q) along a 1D q-path."
        if is_nesting
        else "Bare static Lindhard polarizability chi_0(q) along a 1D q-path."
    )
    parser = subparsers.add_parser(
        command,
        help=title,
        description=(
            f"{title} Uses a 3D energy grid computed via fermi3D (--hr) or loaded "
            "directly from a precomputed .bxsf file (--in-bxsf)."
        ),
    )
    parser.add_argument(
        "--hr",
        type=Path,
        default=None,
        help="Path to Wannier90 seedname_hr.dat file (may be combined with --in-bxsf for consistency verification).",
    )
    parser.add_argument(
        "--in-bxsf",
        "--input-bxsf",
        type=Path,
        default=None,
        dest="input_bxsf",
        metavar="FILE",
        help="Load a precomputed .bxsf 3D band grid instead of diagonalizing H(k) (verified against --hr when also supplied).",
    )
    if is_nesting:
        parser.add_argument(
            "--in-fs",
            "--input-fs",
            type=Path,
            default=None,
            dest="input_fs",
            metavar="FILE",
            help=(
                "Load a saved sparse Fermi3DShell (.npz) file directly for 3D-FFT nesting "
                "(requires a matching Fermi energy via -f or .wout)."
            ),
        )
        parser.add_argument(
            "--out-fs",
            "--save-fs",
            type=Path,
            default=None,
            dest="out_fs",
            metavar="FILE",
            help="Save the sparse Fermi3DShell (--refine >= 1 or --weighting geometric) to a compressed .npz file.",
        )
        parser.add_argument(
            "--refine",
            nargs="+",
            type=int,
            default=[0],
            dest="refine",
            metavar="N",
            help=(
                "Sparse active-voxel refinement factor around E_F for 3D-FFT nesting: "
                "0 uses the coarse grid (default), 1 wraps the coarse grid as a sparse shell, "
                "and N > 1 (or SX SY SZ) subdivides active coarse voxels using --hr."
            ),
        )
        parser.add_argument(
            "--shell-window",
            type=float,
            default=DEFAULT_SHELL_WINDOW,
            dest="shell_window",
            help=(
                "Energy half-window in eV around E_F used to select active coarse voxels when "
                "--refine >= 1 (default: auto = 4.5*sigma + local curvature for gaussian, or "
                "0 + local curvature for geometric; specify a float to override explicitly)."
            ),
        )
        parser.add_argument(
            "--weighting",
            "--nesting-mode",
            choices=("gaussian", "geometric"),
            default=DEFAULT_NESTING_WEIGHTING,
            dest="weighting",
            help=(
                "Fermi-surface nesting weighting: 'gaussian' (default, broadened by --smearing) "
                "or 'geometric' (exact sigma -> 0 Marching Tetrahedra dS/|grad E| via 3D FFT)."
            ),
        )
    parser.add_argument(
        "-k",
        "--qpath",
        "--kpath",
        nargs="+",
        type=str,
        required=True,
        dest="qpath",
        metavar="SEG",
        help="High-symmetry q-point path, e.g. 'Gamma-Y2-C2-Z-G' or 'G-X-M G-Y-N'.",
    )
    parser.add_argument(
        "--nticks",
        "--num-ticks",
        type=int,
        default=None,
        dest="num_ticks",
        help="Number of q-point subdivisions along the reference leg (default: 50).",
    )
    parser.add_argument(
        "--nk",
        "--grid",
        nargs="+",
        type=int,
        default=None,
        dest="grid3d",
        metavar="N",
        help=(
            f"3D k-mesh resolution for --hr: one int N (N x N x N) or three ints NX NY NZ "
            f"(default: {DEFAULT_FERMI3D_GRID[0]} x {DEFAULT_FERMI3D_GRID[1]} x {DEFAULT_FERMI3D_GRID[2]})."
        ),
    )
    if is_nesting:
        parser.add_argument(
            "--smearing",
            "--sigma",
            type=float,
            default=None,
            dest="smearing",
            help=(
                f"Gaussian delta-function broadening sigma in eV "
                f"(default: {DEFAULT_NESTING_SMEARING} eV)."
            ),
        )
    else:
        smear_group = parser.add_mutually_exclusive_group(required=False)
        smear_group.add_argument(
            "--smearing",
            "--sigma",
            type=float,
            default=None,
            dest="smearing",
            help=(
                f"Fermi-Dirac thermal smearing k_B*T in eV "
                f"(default: {DEFAULT_LINDHARD_SMEARING} eV ~ 290 K)."
            ),
        )
        smear_group.add_argument(
            "-T",
            "--temperature",
            type=float,
            default=None,
            dest="temperature",
            help="Electronic temperature T in Kelvin (sets k_B*T smearing).",
        )
        parser.add_argument(
            "--eta",
            type=float,
            default=DEFAULT_LINDHARD_ETA,
            help=f"Optional Lorentzian damping eta in eV (default: {DEFAULT_LINDHARD_ETA} eV).",
        )
        parser.add_argument(
            "--ewin",
            "--energy-window",
            type=float,
            default=None,
            dest="energy_window",
            help="Optional half-window in eV around E_F (restrict bands to [E_F-ewin, E_F+ewin]).",
        )
    parser.add_argument(
        "--ylim",
        nargs=2,
        type=float,
        metavar=("YMIN", "YMAX"),
        default=None,
        dest="y_limits",
        help="Y-axis plot limits (default: auto-scaled).",
    )
    parser.add_argument(
        "-f",
        "--fermi",
        "--fermi-energy",
        type=str,
        default=None,
        metavar="EF_OR_FILE",
        dest="fermi_energy",
        help=(
            "Fermi energy in eV (float) or path to .win / OUTCAR. "
            "With --in-bxsf, defaults to the Fermi energy stored in the .bxsf file."
        ),
    )
    parser.add_argument(
        "--savefig",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"Save the {command} figure to FILE instead of displaying it.",
    )
    parser.add_argument(
        "--no-degeneracy-division",
        action="store_true",
        help="Keep raw H(R) values in read_hr_dat instead of dividing by g(R).",
    )
    tr_group = parser.add_mutually_exclusive_group(required=False)
    tr_group.add_argument(
        "--tr-symm",
        "--tr_symm",
        action="store_true",
        dest="tr_symm",
        default=None,
        help="Force time-reversal symmetry k-grid reduction when computing from --hr.",
    )
    tr_group.add_argument(
        "--no-tr-symm",
        "--no_tr_symm",
        action="store_false",
        dest="tr_symm",
        help="Disable time-reversal symmetry reduction when computing from --hr.",
    )
    parser.add_argument(
        "--no-sym",
        "--no_sym",
        action="store_true",
        dest="no_sym",
        help="Disable crystal space-group symmetries when computing from --hr.",
    )
    _add_shared_args(parser, suppress_default=True)


def _add_response2d_subparser(
    subparsers: argparse._SubParsersAction,
    *,
    command: str,
    aliases: Sequence[str],
    mode: ResponseMode,
) -> None:
    """Register ``nesting2D`` or ``lindhard2D`` subcommand on ``subparsers``."""
    is_nesting = mode == "nesting"
    title = (
        "2D bare Fermi-surface nesting map xi(q) on a reciprocal plane."
        if is_nesting
        else "2D bare static Lindhard polarizability map chi_0(q) on a reciprocal plane."
    )
    parser = subparsers.add_parser(
        command,
        aliases=list(aliases),
        help=title,
        description=(
            f"{title} Uses a 3D energy grid computed via fermi3D (--hr) or loaded "
            "from a precomputed .bxsf file (--in-bxsf), with symmetry reduction on both "
            "the 3D k-mesh and the 2D q-plane."
        ),
    )
    parser.add_argument(
        "--hr",
        type=Path,
        default=None,
        help="Path to Wannier90 seedname_hr.dat file (may be combined with --in-bxsf for consistency verification).",
    )
    parser.add_argument(
        "--in-bxsf",
        "--input-bxsf",
        type=Path,
        default=None,
        dest="input_bxsf",
        metavar="FILE",
        help="Load a precomputed .bxsf 3D band grid instead of diagonalizing H(k) (verified against --hr when also supplied).",
    )
    if is_nesting:
        parser.add_argument(
            "--in-fs",
            "--input-fs",
            type=Path,
            default=None,
            dest="input_fs",
            metavar="FILE",
            help=(
                "Load a saved sparse Fermi3DShell (.npz) file directly for 3D-FFT nesting "
                "(requires a matching Fermi energy via -f or .wout)."
            ),
        )
        parser.add_argument(
            "--out-fs",
            "--save-fs",
            type=Path,
            default=None,
            dest="out_fs",
            metavar="FILE",
            help="Save the sparse Fermi3DShell (--refine >= 1 or --weighting geometric) to a compressed .npz file.",
        )
        parser.add_argument(
            "--refine",
            nargs="+",
            type=int,
            default=[0],
            dest="refine",
            metavar="N",
            help=(
                "Sparse active-voxel refinement factor around E_F for 3D-FFT nesting: "
                "0 uses the coarse grid (default), 1 wraps the coarse grid as a sparse shell, "
                "and N > 1 (or SX SY SZ) subdivides active coarse voxels using --hr."
            ),
        )
        parser.add_argument(
            "--shell-window",
            type=float,
            default=DEFAULT_SHELL_WINDOW,
            dest="shell_window",
            help=(
                "Energy half-window in eV around E_F used to select active coarse voxels when "
                "--refine >= 1 (default: auto = 4.5*sigma + local curvature for gaussian, or "
                "0 + local curvature for geometric; specify a float to override explicitly)."
            ),
        )
        parser.add_argument(
            "--weighting",
            "--nesting-mode",
            choices=("gaussian", "geometric"),
            default=DEFAULT_NESTING_WEIGHTING,
            dest="weighting",
            help=(
                "Fermi-surface nesting weighting: 'gaussian' (default, broadened by --smearing) "
                "or 'geometric' (exact sigma -> 0 Marching Tetrahedra dS/|grad E| via 3D FFT)."
            ),
        )
    plane_group = parser.add_mutually_exclusive_group(required=False)
    plane_group.add_argument(
        "--qx",
        "--kx",
        type=float,
        default=None,
        dest="qx",
        help="Fix fractional qx plane (qx, qy, qz).",
    )
    plane_group.add_argument(
        "--qy",
        "--ky",
        type=float,
        default=None,
        dest="qy",
        help="Fix fractional qy plane (qx, qy, qz).",
    )
    plane_group.add_argument(
        "--qz",
        "--kz",
        type=float,
        default=None,
        dest="qz",
        help="Fix fractional qz plane (qx, qy, qz). Default when none given: --qz 0.0.",
    )
    parser.add_argument(
        "--gamma",
        action="store_true",
        help="Center the 2D q-plane around Gamma ([-0.5, 0.5]^2 instead of [0, 1]^2).",
    )
    parser.add_argument(
        "--bz",
        action="store_true",
        help="Clip and plot on the exact 2D 1st Brillouin zone polygon (in Ang^-1).",
    )
    parser.add_argument(
        "--nq",
        "--qgrid",
        nargs="+",
        type=int,
        default=None,
        dest="qgrid",
        metavar="N",
        help=(
            f"2D q-plane mesh resolution: one int N (N x N) or two ints NQX NQY "
            f"(default: {DEFAULT_RESPONSE2D_QGRID[0]} x {DEFAULT_RESPONSE2D_QGRID[1]})."
        ),
    )
    parser.add_argument(
        "--nk",
        "--grid",
        nargs="+",
        type=int,
        default=None,
        dest="grid3d",
        metavar="N",
        help=(
            f"3D k-mesh resolution for --hr: one int N (N x N x N) or three ints NX NY NZ "
            f"(default: {DEFAULT_FERMI3D_GRID[0]} x {DEFAULT_FERMI3D_GRID[1]} x {DEFAULT_FERMI3D_GRID[2]})."
        ),
    )
    if is_nesting:
        parser.add_argument(
            "--smearing",
            "--sigma",
            type=float,
            default=None,
            dest="smearing",
            help=(
                f"Gaussian delta-function broadening sigma in eV "
                f"(default: {DEFAULT_NESTING_SMEARING} eV)."
            ),
        )
    else:
        smear_group = parser.add_mutually_exclusive_group(required=False)
        smear_group.add_argument(
            "--smearing",
            "--sigma",
            type=float,
            default=None,
            dest="smearing",
            help=(
                f"Fermi-Dirac thermal smearing k_B*T in eV "
                f"(default: {DEFAULT_LINDHARD_SMEARING} eV ~ 290 K)."
            ),
        )
        smear_group.add_argument(
            "-T",
            "--temperature",
            type=float,
            default=None,
            dest="temperature",
            help="Electronic temperature T in Kelvin (sets k_B*T smearing).",
        )
        parser.add_argument(
            "--eta",
            type=float,
            default=DEFAULT_LINDHARD_ETA,
            help=f"Optional Lorentzian damping eta in eV (default: {DEFAULT_LINDHARD_ETA} eV).",
        )
        parser.add_argument(
            "--ewin",
            "--energy-window",
            type=float,
            default=None,
            dest="energy_window",
            help="Optional half-window in eV around E_F (restrict bands to [E_F-ewin, E_F+ewin]).",
        )
    parser.add_argument(
        "-f",
        "--fermi",
        "--fermi-energy",
        type=str,
        default=None,
        metavar="EF_OR_FILE",
        dest="fermi_energy",
        help=(
            "Fermi energy in eV (float) or path to .win / OUTCAR. "
            "With --in-bxsf, defaults to the Fermi energy stored in the .bxsf file."
        ),
    )
    parser.add_argument(
        "--cmap",
        "--colormap",
        type=str,
        default=None,
        dest="colormap",
        help="Matplotlib colormap name for the 2D response heatmap (default: viridis).",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=None,
        metavar="VMAX",
        dest="vmax",
        help=(
            "Upper colorbar saturation limit (minimum is always 0.0; useful for "
            "suppressing the trivial Gamma self-nesting peak)."
        ),
    )
    parser.add_argument(
        "--savefig",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"Save the {command} figure to FILE instead of displaying it.",
    )
    parser.add_argument(
        "--no-degeneracy-division",
        action="store_true",
        help="Keep raw H(R) values in read_hr_dat instead of dividing by g(R).",
    )
    tr_group = parser.add_mutually_exclusive_group(required=False)
    tr_group.add_argument(
        "--tr-symm",
        "--tr_symm",
        action="store_true",
        dest="tr_symm",
        default=None,
        help="Force time-reversal / q <-> -q symmetry across 3D k-mesh and 2D q-plane.",
    )
    tr_group.add_argument(
        "--no-tr-symm",
        "--no_tr_symm",
        action="store_false",
        dest="tr_symm",
        help="Disable time-reversal / q <-> -q symmetry across 3D k-mesh and 2D q-plane.",
    )
    parser.add_argument(
        "--no-sym",
        "--no_sym",
        action="store_true",
        dest="no_sym",
        help="Disable crystal space-group symmetries across both 3D k-mesh and 2D q-plane.",
    )
    _add_shared_args(parser, suppress_default=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the top-level ``argparse`` CLI parser for ``qm-wannier``."""
    parser = argparse.ArgumentParser(
        prog="qm-wannier",
        description=(
            "Wannier90 post-processing, electronic-structure diagnostics, "
            "and tight-binding calculations."
        ),
    )
    _add_shared_args(parser)

    subparsers = parser.add_subparsers(
        dest="command",
        metavar="{bands,fermi2D,fermi3D,nesting1D,lindhard1D,nesting2D,lindhard2D}",
        help="Available post-processing commands.",
    )
    _add_bands_subparser(subparsers)
    _add_fermi2d_subparser(subparsers)
    _add_fermi3d_subparser(subparsers)
    _add_response1d_subparser(subparsers, command="nesting1D", mode="nesting")
    _add_response1d_subparser(subparsers, command="lindhard1D", mode="lindhard")
    _add_response2d_subparser(
        subparsers, command="nesting2D", aliases=("nesting2d",), mode="nesting"
    )
    _add_response2d_subparser(
        subparsers, command="lindhard2D", aliases=("lindhard2d",), mode="lindhard"
    )
    return parser


def parse_cli_args(argv: Sequence[str] | None = None) -> ParsedCLIArgs:
    """Parse and normalize command-line arguments into a :class:`ParsedCLIArgs`."""
    parser = build_arg_parser()
    ns = parser.parse_args(argv)

    verbosity = verbosity_from_args(ns)
    strict = bool(getattr(ns, "strict", False))
    no_code = bool(getattr(ns, "no_code", False))
    wout = getattr(ns, "wout", None)
    spinors_override: bool | None = getattr(ns, "spinors_override", None)
    spin_order: SpinOrder | None = getattr(ns, "spin_order", None)
    command: str | None = ns.command

    if command is None:
        return ParsedCLIArgs(
            command=None,
            wout=wout,
            strict=strict,
            verbosity=verbosity,
            spinors_override=spinors_override,
            spin_order=spin_order,
            no_code=no_code,
        )

    color_limits = (
        (float(ns.color_limits[0]), float(ns.color_limits[1]))
        if getattr(ns, "color_limits", None) is not None
        else None
    )

    if command == "bands":
        kpath_raw = " ".join(ns.kpath) if ns.kpath is not None else None
        energy_limits = (
            (float(ns.energy_limits[0]), float(ns.energy_limits[1]))
            if ns.energy_limits is not None
            else None
        )
        return ParsedCLIArgs(
            command="bands",
            wout=wout,
            strict=strict,
            verbosity=verbosity,
            spinors_override=spinors_override,
            spin_order=spin_order,
            no_code=no_code,
            hr=ns.hr,
            band_dat=ns.band_dat,
            kpath_raw=kpath_raw,
            energy_limits=energy_limits,
            num_ticks=ns.num_ticks,
            fermi_raw=ns.fermi_energy,
            wf=ns.wf,
            colormap=ns.colormap,
            color_limits=color_limits,
            savefig=ns.savefig,
            divide_by_degeneracy=not ns.no_degeneracy_division,
        )

    if command == "fermi2D":
        fixed_axis: FixedAxis
        fixed_value: float
        if ns.kx is not None:
            fixed_axis, fixed_value = "kx", float(ns.kx)
        elif ns.ky is not None:
            fixed_axis, fixed_value = "ky", float(ns.ky)
        elif ns.kz is not None:
            fixed_axis, fixed_value = "kz", float(ns.kz)
        else:
            fixed_axis, fixed_value = "kz", 0.0

        if ns.grid is None:
            grid = DEFAULT_FERMI2D_GRID
        elif len(ns.grid) == 1:
            grid = (int(ns.grid[0]), int(ns.grid[0]))
        elif len(ns.grid) == 2:
            grid = (int(ns.grid[0]), int(ns.grid[1]))
        else:
            parser.error("--nk / --grid expects 1 or 2 integers (N or NX NY).")

        return ParsedCLIArgs(
            command="fermi2D",
            wout=wout,
            strict=strict,
            verbosity=verbosity,
            spinors_override=spinors_override,
            spin_order=spin_order,
            no_code=no_code,
            hr=ns.hr,
            fixed_axis=fixed_axis,
            fixed_value=fixed_value,
            gamma_centered=bool(ns.gamma),
            bz=bool(ns.bz),
            grid=grid,
            fermi_raw=ns.fermi_energy,
            wf=ns.wf,
            fermi_velocity=bool(ns.fermi_velocity),
            colormap=ns.colormap,
            color_limits=color_limits,
            savefig=ns.savefig,
            divide_by_degeneracy=not ns.no_degeneracy_division,
        )

    if command == "fermi3D":
        if ns.hr is None and ns.input_bxsf is None and ns.input_fs is None:
            parser.error("One of --hr, --in-bxsf/--input-bxsf, or --in-fs/--input-fs is required.")
        grid3d_explicit = ns.grid3d is not None
        if ns.grid3d is None:
            grid3d = DEFAULT_FERMI3D_GRID
        elif len(ns.grid3d) == 1:
            n = int(ns.grid3d[0])
            grid3d = (n, n, n)
        elif len(ns.grid3d) == 3:
            grid3d = (int(ns.grid3d[0]), int(ns.grid3d[1]), int(ns.grid3d[2]))
        else:
            parser.error("--nk / --grid expects 1 or 3 integers (N or NX NY NZ).")

        if ns.refine is None or len(ns.refine) == 0:
            refine_3d = (0, 0, 0)
        elif len(ns.refine) == 1:
            r = int(ns.refine[0])
            refine_3d = (r, r, r)
        elif len(ns.refine) == 3:
            refine_3d = (int(ns.refine[0]), int(ns.refine[1]), int(ns.refine[2]))
        else:
            parser.error("--refine expects 1 or 3 integers (N or SX SY SZ).")

        return ParsedCLIArgs(
            command="fermi3D",
            wout=wout,
            strict=strict,
            verbosity=verbosity,
            spinors_override=spinors_override,
            spin_order=spin_order,
            no_code=no_code,
            hr=ns.hr,
            input_bxsf=ns.input_bxsf,
            input_fs=ns.input_fs,
            out_fs=ns.out_fs,
            grid3d=grid3d,
            grid3d_explicit=grid3d_explicit,
            refine=refine_3d,
            shell_window=None if ns.shell_window is None else float(ns.shell_window),
            gamma_centered=bool(ns.gamma),
            bz=bool(ns.bz),
            fermi_raw=ns.fermi_energy,
            wf=ns.wf,
            fermi_velocity=bool(ns.fermi_velocity),
            colormap=ns.colormap,
            color_limits=color_limits,
            elev=ns.elev,
            azim=ns.azim,
            savefig=ns.savefig,
            bxsf=ns.bxsf,
            all_bands=bool(ns.all_bands),
            no_plot=bool(ns.no_plot),
            tr_symm=ns.tr_symm,
            use_sym=not bool(ns.no_sym),
            divide_by_degeneracy=not ns.no_degeneracy_division,
        )

    if command in ("nesting1D", "lindhard1D"):
        input_fs_1d = getattr(ns, "input_fs", None)
        out_fs_1d = getattr(ns, "out_fs", None)
        if ns.hr is None and ns.input_bxsf is None and input_fs_1d is None:
            if command == "nesting1D":
                parser.error("One of --hr, --in-bxsf/--input-bxsf, or --in-fs/--input-fs is required.")
            parser.error("One of --hr or --in-bxsf/--input-bxsf is required.")
        grid3d_explicit = ns.grid3d is not None
        if ns.grid3d is None:
            grid3d = DEFAULT_FERMI3D_GRID
        elif len(ns.grid3d) == 1:
            n = int(ns.grid3d[0])
            grid3d = (n, n, n)
        elif len(ns.grid3d) == 3:
            grid3d = (int(ns.grid3d[0]), int(ns.grid3d[1]), int(ns.grid3d[2]))
        else:
            parser.error("--nk / --grid expects 1 or 3 integers (N or NX NY NZ).")

        raw_refine_1d = getattr(ns, "refine", None)
        if raw_refine_1d is None or len(raw_refine_1d) == 0:
            refine_1d = (0, 0, 0)
        elif len(raw_refine_1d) == 1:
            r = int(raw_refine_1d[0])
            refine_1d = (r, r, r)
        elif len(raw_refine_1d) == 3:
            refine_1d = (int(raw_refine_1d[0]), int(raw_refine_1d[1]), int(raw_refine_1d[2]))
        else:
            parser.error("--refine expects 1 or 3 integers (N or SX SY SZ).")

        qpath_raw = " ".join(ns.qpath) if ns.qpath is not None else None
        y_limits = (
            (float(ns.y_limits[0]), float(ns.y_limits[1]))
            if ns.y_limits is not None
            else None
        )
        smearing = ns.smearing
        temp = getattr(ns, "temperature", None)
        if temp is not None:
            if temp <= 0.0:
                parser.error("--temperature must be > 0 K.")
            smearing = float(temp) * KB_EV_PER_K

        return ParsedCLIArgs(
            command=command,
            wout=wout,
            strict=strict,
            verbosity=verbosity,
            spinors_override=spinors_override,
            spin_order=spin_order,
            no_code=no_code,
            hr=ns.hr,
            input_bxsf=ns.input_bxsf,
            input_fs=input_fs_1d,
            out_fs=out_fs_1d,
            kpath_raw=qpath_raw,
            num_ticks=ns.num_ticks,
            grid3d=grid3d,
            grid3d_explicit=grid3d_explicit,
            refine=refine_1d,
            shell_window=(
                None
                if getattr(ns, "shell_window", None) is None
                else float(ns.shell_window)
            ),
            weighting=getattr(ns, "weighting", DEFAULT_NESTING_WEIGHTING),
            fermi_raw=ns.fermi_energy,
            smearing=smearing,
            eta=float(getattr(ns, "eta", DEFAULT_LINDHARD_ETA)),
            energy_window=getattr(ns, "energy_window", None),
            y_limits=y_limits,
            tr_symm=ns.tr_symm,
            use_sym=not bool(ns.no_sym),
            savefig=ns.savefig,
            divide_by_degeneracy=not ns.no_degeneracy_division,
        )

    if command in ("nesting2D", "nesting2d", "lindhard2D", "lindhard2d"):
        canonical_cmd = "nesting2D" if command.lower() == "nesting2d" else "lindhard2D"
        input_fs_2d = getattr(ns, "input_fs", None)
        out_fs_2d = getattr(ns, "out_fs", None)
        if ns.hr is None and ns.input_bxsf is None and input_fs_2d is None:
            if canonical_cmd == "nesting2D":
                parser.error("One of --hr, --in-bxsf/--input-bxsf, or --in-fs/--input-fs is required.")
            parser.error("One of --hr or --in-bxsf/--input-bxsf is required.")
        fixed_axis_q: FixedAxis
        fixed_value_q: float
        if ns.qx is not None:
            fixed_axis_q, fixed_value_q = "kx", float(ns.qx)
        elif ns.qy is not None:
            fixed_axis_q, fixed_value_q = "ky", float(ns.qy)
        elif ns.qz is not None:
            fixed_axis_q, fixed_value_q = "kz", float(ns.qz)
        else:
            fixed_axis_q, fixed_value_q = "kz", 0.0

        if ns.qgrid is None:
            qgrid = DEFAULT_RESPONSE2D_QGRID
        elif len(ns.qgrid) == 1:
            qgrid = (int(ns.qgrid[0]), int(ns.qgrid[0]))
        elif len(ns.qgrid) == 2:
            qgrid = (int(ns.qgrid[0]), int(ns.qgrid[1]))
        else:
            parser.error("--nq / --qgrid expects 1 or 2 integers (N or NQX NQY).")

        grid3d_explicit = ns.grid3d is not None
        if ns.grid3d is None:
            grid3d = DEFAULT_FERMI3D_GRID
        elif len(ns.grid3d) == 1:
            n = int(ns.grid3d[0])
            grid3d = (n, n, n)
        elif len(ns.grid3d) == 3:
            grid3d = (int(ns.grid3d[0]), int(ns.grid3d[1]), int(ns.grid3d[2]))
        else:
            parser.error("--nk / --grid expects 1 or 3 integers (N or NX NY NZ).")

        raw_refine_2d = getattr(ns, "refine", None)
        if raw_refine_2d is None or len(raw_refine_2d) == 0:
            refine_2d = (0, 0, 0)
        elif len(raw_refine_2d) == 1:
            r = int(raw_refine_2d[0])
            refine_2d = (r, r, r)
        elif len(raw_refine_2d) == 3:
            refine_2d = (int(raw_refine_2d[0]), int(raw_refine_2d[1]), int(raw_refine_2d[2]))
        else:
            parser.error("--refine expects 1 or 3 integers (N or SX SY SZ).")

        smearing = ns.smearing
        temp = getattr(ns, "temperature", None)
        if temp is not None:
            if temp <= 0.0:
                parser.error("--temperature must be > 0 K.")
            smearing = float(temp) * KB_EV_PER_K

        return ParsedCLIArgs(
            command=canonical_cmd,
            wout=wout,
            strict=strict,
            verbosity=verbosity,
            spinors_override=spinors_override,
            spin_order=spin_order,
            no_code=no_code,
            hr=ns.hr,
            input_bxsf=ns.input_bxsf,
            input_fs=input_fs_2d,
            out_fs=out_fs_2d,
            fixed_axis=fixed_axis_q,
            fixed_value=fixed_value_q,
            gamma_centered=bool(ns.gamma),
            bz=bool(ns.bz),
            qgrid=qgrid,
            grid3d=grid3d,
            grid3d_explicit=grid3d_explicit,
            refine=refine_2d,
            shell_window=(
                None
                if getattr(ns, "shell_window", None) is None
                else float(ns.shell_window)
            ),
            weighting=getattr(ns, "weighting", DEFAULT_NESTING_WEIGHTING),
            fermi_raw=ns.fermi_energy,
            smearing=smearing,
            eta=float(getattr(ns, "eta", DEFAULT_LINDHARD_ETA)),
            energy_window=getattr(ns, "energy_window", None),
            colormap=ns.colormap,
            vmax=ns.vmax,
            tr_symm=ns.tr_symm,
            use_sym=not bool(ns.no_sym),
            savefig=ns.savefig,
            divide_by_degeneracy=not ns.no_degeneracy_division,
        )

    raise QMWannierIOError(f"Unsupported command: {command!r}")


# ---------------------------------------------------------------------------
# High-level CLI loading, config-building, and summary helpers
# ---------------------------------------------------------------------------


def load_wout_if_available(
    wout_arg: Path | None,
    *,
    required: bool,
    strict: bool,
    verbosity: int,
    logger: logging.Logger,
) -> WoutData | None:
    """Parse ``.wout`` from ``wout_arg`` or via smart search in ``"./"``."""
    wout_parser = WoutParser(
        verbosity=verbosity,
        strict=strict,
        logger=logger,
    )
    if wout_arg is not None:
        return wout_parser.parse_file(wout_arg)

    try:
        return wout_parser.parse_file(None)
    except FileNotFoundError:
        if required:
            raise
        logger.info("No .wout file found in './'; continuing without .wout metadata.")
        return None


def resolve_fermi_cli_arg(
    raw: str | None,
    *,
    strict: bool,
    verbosity: int,
    logger: logging.Logger,
) -> tuple[float | None, WinData | None, VaspData | None]:
    """Resolve ``-f`` / ``--fermi`` as either a float (eV) or a ``.win`` / VASP ``OUT*`` file.

    Returns ``(fermi_energy, win_data, vasp_data)`` so spinor metadata parsed
    from the Fermi-level file is reused without re-reading disk.
    """
    if raw is None:
        return None, None, None
    try:
        return float(raw), None, None
    except ValueError:
        pass

    file_path = Path(raw)
    win_data: WinData | None = None
    vasp_data: VaspData | None = None

    if file_path.suffix.lower() == ".win":
        win_data = WinParser(
            verbosity=verbosity,
            strict=strict,
            logger=logger,
        ).parse_file(file_path)
        ef = win_data.fermi_energy
    elif "OUT" in file_path.name:
        vasp_data = VaspParser(
            verbosity=verbosity,
            strict=strict,
            logger=logger,
        ).parse_file(file_path)
        ef = vasp_data.fermi_energy
    else:
        raise QMWannierIOError(
            f"Cannot determine Fermi-level file type for {file_path!r}: "
            "expected a Wannier90 '.win' file or a VASP file containing 'OUT' (e.g., OUTCAR)."
        )

    if ef is None:
        logger.warning(
            "No Fermi energy found in %r; falling back to .wout or 0.0 eV.",
            raw,
        )
    return ef, win_data, vasp_data


def load_companion_win(
    wout: WoutData | None,
    *,
    strict: bool,
    verbosity: int,
    logger: logging.Logger,
) -> WinData | None:
    """Parse a companion ``.win`` file next to ``wout`` if one exists."""
    win_path = find_companion_win(wout.source if wout is not None else None)
    if win_path is None:
        return None
    return WinParser(
        verbosity=verbosity,
        strict=strict,
        logger=logger,
    ).parse_file(win_path)


# Example (direct Python usage without CLI `args`):
#   wout, fermi_energy, spin_meta = load_calculation_inputs(
#       wout="wannier90.wout",
#       fermi="OUTCAR",           # or "wannier90.win", or a float like 5.8733
#       strict=False,
#       spinors=None,             # auto-detect from .win / OUTCAR / .wout
#       spin_order="interleaved", # or "blocked"
#       verbosity=1,              # 0=WARNING, 1=INFO (-v), 2=DEBUG (-vv), -1=ERROR (-q)
#   )
def load_calculation_inputs(
    *,
    wout: str | Path | None = None,
    fermi: float | str | Path | None = None,
    require_wout: bool = False,
    strict: bool = False,
    spinors: bool | None = None,
    spin_order: SpinOrder | None = None,
    verbosity: int = 0,
    logger: logging.Logger | None = None,
) -> tuple[WoutData | None, float | None, SpinMetadata]:
    """Parse ``.wout``, Fermi source (float / ``.win`` / ``OUTCAR``), companion ``.win``, and spin metadata."""
    log = configure_logging(verbosity, logger=logger)
    wout_path = Path(wout) if wout is not None else None
    fermi_raw = str(fermi) if fermi is not None else None

    wout_data = load_wout_if_available(
        wout_path,
        required=require_wout,
        strict=strict,
        verbosity=verbosity,
        logger=log,
    )
    fermi_energy, win, vasp = resolve_fermi_cli_arg(
        fermi_raw,
        strict=strict,
        verbosity=verbosity,
        logger=log,
    )
    if win is None:
        win = load_companion_win(
            wout_data,
            strict=strict,
            verbosity=verbosity,
            logger=log,
        )

    spin_meta = resolve_spin_metadata(
        wout=wout_data,
        win=win,
        vasp=vasp,
        explicit_spinors=spinors,
        explicit_spin_order=spin_order,
        verbosity=verbosity,
        logger=log,
    )
    return wout_data, fermi_energy, spin_meta


def build_band_config(
    args: ParsedCLIArgs,
    *,
    wout: WoutData | None,
    spin_meta: SpinMetadata,
    fermi_energy: float | None,
) -> BandPlotConfig:
    """Construct a validated :class:`BandPlotConfig` from :class:`ParsedCLIArgs`."""
    return BandPlotConfig(
        wout=wout,
        spin_metadata=spin_meta,
        hr_path=args.hr,
        band_dat_path=args.band_dat,
        kpath_raw=args.kpath_raw,
        energy_limits=args.energy_limits,
        num_ticks=args.num_ticks,
        fermi_energy=fermi_energy,
        wf_raw=args.wf,
        colormap=args.colormap,
        color_limits=args.color_limits,
        savefig=args.savefig,
        divide_by_degeneracy=args.divide_by_degeneracy,
        verbosity=args.verbosity,
    )


def build_fermi2d_config(
    args: ParsedCLIArgs,
    *,
    wout: WoutData | None,
    spin_meta: SpinMetadata,
    fermi_energy: float | None,
) -> Fermi2DConfig:
    """Construct a validated :class:`Fermi2DConfig` from :class:`ParsedCLIArgs`."""
    if args.hr is None:
        raise Fermi2DError("A Wannier90 _hr.dat file (--hr) must be provided for fermi2D.")
    return Fermi2DConfig(
        wout=wout,
        spin_metadata=spin_meta,
        hr_path=args.hr,
        fixed_axis=args.fixed_axis,
        fixed_value=args.fixed_value,
        gamma_centered=args.gamma_centered,
        bz=args.bz,
        grid=args.grid,
        fermi_energy=fermi_energy,
        wf_raw=args.wf,
        fermi_velocity=args.fermi_velocity,
        colormap=args.colormap,
        color_limits=args.color_limits,
        savefig=args.savefig,
        divide_by_degeneracy=args.divide_by_degeneracy,
        verbosity=args.verbosity,
    )


def build_fermi3d_config(
    args: ParsedCLIArgs,
    *,
    wout: WoutData | None,
    spin_meta: SpinMetadata,
    fermi_energy: float | None,
) -> Fermi3DConfig:
    """Construct a validated :class:`Fermi3DConfig` from :class:`ParsedCLIArgs`."""
    if args.hr is None and args.input_bxsf is None and args.input_fs is None:
        raise Fermi3DError(
            "One of --hr (_hr.dat), --in-bxsf (.bxsf), or --in-fs (.npz) "
            "must be provided for fermi3D."
        )
    return Fermi3DConfig(
        wout=wout,
        spin_metadata=spin_meta,
        hr_path=args.hr,
        input_bxsf_path=args.input_bxsf,
        input_fs_path=args.input_fs,
        grid=args.grid3d,
        grid_explicit=args.grid3d_explicit,
        refine=args.refine,
        shell_window=args.shell_window,
        gamma_centered=args.gamma_centered,
        bz=args.bz,
        fermi_energy=fermi_energy,
        wf_raw=args.wf,
        fermi_velocity=args.fermi_velocity,
        colormap=args.colormap,
        color_limits=args.color_limits,
        elev=args.elev,
        azim=args.azim,
        savefig=args.savefig,
        bxsf_path=args.bxsf,
        out_fs_path=args.out_fs,
        all_bands=args.all_bands,
        no_plot=args.no_plot,
        tr_symm=args.tr_symm,
        use_sym=args.use_sym,
        divide_by_degeneracy=args.divide_by_degeneracy,
        verbosity=args.verbosity,
    )


def build_response1d_config(
    args: ParsedCLIArgs,
    *,
    wout: WoutData | None,
    spin_meta: SpinMetadata,
    fermi_energy: float | None,
) -> Response1DConfig:
    """Construct a validated :class:`Response1DConfig` for ``nesting1D`` or ``lindhard1D``."""
    if args.command == "nesting1D":
        mode: ResponseMode = "nesting"
    elif args.command == "lindhard1D":
        mode = "lindhard"
    else:
        raise ResponseError(f"Expected command 'nesting1D' or 'lindhard1D', got {args.command!r}.")

    return Response1DConfig(
        mode=mode,
        wout=wout,
        spin_metadata=spin_meta,
        hr_path=args.hr,
        input_bxsf_path=args.input_bxsf,
        input_fs_path=args.input_fs if mode == "nesting" else None,
        out_fs_path=args.out_fs if mode == "nesting" else None,
        qpath_raw=args.kpath_raw,
        num_ticks=args.num_ticks,
        grid=args.grid3d,
        grid_explicit=args.grid3d_explicit,
        refine=args.refine if mode == "nesting" else (0, 0, 0),
        shell_window=args.shell_window,
        weighting=args.weighting if mode == "nesting" else DEFAULT_NESTING_WEIGHTING,
        fermi_energy=fermi_energy,
        smearing=args.smearing,
        eta=args.eta,
        energy_window=args.energy_window,
        y_limits=args.y_limits,
        tr_symm=args.tr_symm,
        use_sym=args.use_sym,
        savefig=args.savefig,
        divide_by_degeneracy=args.divide_by_degeneracy,
        verbosity=args.verbosity,
    )


def build_response2d_config(
    args: ParsedCLIArgs,
    *,
    wout: WoutData | None,
    spin_meta: SpinMetadata,
    fermi_energy: float | None,
) -> Response2DConfig:
    """Construct a validated :class:`Response2DConfig` for ``nesting2D`` or ``lindhard2D``."""
    if args.command == "nesting2D":
        mode: ResponseMode = "nesting"
    elif args.command == "lindhard2D":
        mode = "lindhard"
    else:
        raise ResponseError(
            f"Expected command 'nesting2D' or 'lindhard2D', got {args.command!r}."
        )

    return Response2DConfig(
        mode=mode,
        wout=wout,
        spin_metadata=spin_meta,
        hr_path=args.hr,
        input_bxsf_path=args.input_bxsf,
        input_fs_path=args.input_fs if mode == "nesting" else None,
        out_fs_path=args.out_fs if mode == "nesting" else None,
        fixed_axis=args.fixed_axis,
        fixed_value=args.fixed_value,
        gamma_centered=args.gamma_centered,
        bz=args.bz,
        qgrid=args.qgrid,
        grid=args.grid3d,
        grid_explicit=args.grid3d_explicit,
        refine=args.refine if mode == "nesting" else (0, 0, 0),
        shell_window=args.shell_window,
        weighting=args.weighting if mode == "nesting" else DEFAULT_NESTING_WEIGHTING,
        fermi_energy=fermi_energy,
        smearing=args.smearing,
        eta=args.eta,
        energy_window=args.energy_window,
        colormap=args.colormap,
        vmax=args.vmax,
        tr_symm=args.tr_symm,
        use_sym=args.use_sym,
        savefig=args.savefig,
        divide_by_degeneracy=args.divide_by_degeneracy,
        verbosity=args.verbosity,
    )


def print_wout_summary(wout: WoutData, spin_meta: SpinMetadata) -> None:
    """Print a concise summary of a parsed Wannier90 ``.wout`` file and spin metadata."""
    print(f"[wout] {wout.source}")
    print(
        f"  num_wann={wout.num_wann}, num_bands={wout.num_bands}, "
        f"mp_grid={wout.mp_grid}, num_kpts={wout.num_kpts}"
    )
    print(
        f"  spinors={spin_meta.spinors} (source={spin_meta.source}, "
        f"spin_order={spin_meta.spin_order})"
    )
    print(
        f"  units={wout.source_length_unit} -> {wout.length_unit}, "
        f"volume={wout.cell_volume} Ang^3, atoms={len(wout.atoms)}"
    )
    print(
        f"  omega_total={wout.omega_total} Ang^2 "
        f"(I={wout.omega_i}, D={wout.omega_d}, OD={wout.omega_od})"
    )
    print(
        f"  converged: disentanglement={wout.converged_disentanglement}, "
        f"wannierise={wout.converged_wannierise}, warnings={len(wout.warnings)}"
    )
