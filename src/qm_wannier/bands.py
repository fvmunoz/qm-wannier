"""Band-structure calculation and plotting for ``qm-wannier``.

This module receives already-parsed crystal/Wannier metadata (:class:`WoutData`)
from the CLI entry point, resolves user-provided high-symmetry k-point labels
via ``seekpath`` into Wannier90 reciprocal-space coordinates, computes tight-binding
eigenvalues via vectorized Fourier interpolation + batched Hermitian
diagonalization, and renders plots via :class:`BandStructurePlotter`.

Units:
    - Energies (``energies``, ``energy_limits``, ``fermi_energy``): **eV**
    - Fractional reciprocal coordinates: dimensionless multiples of
      :math:`(\\mathbf{b}_1, \\mathbf{b}_2, \\mathbf{b}_3)`
    - Cartesian reciprocal coordinates and path distances: **Å^-1**
      (Wannier90 :math:`2\\pi` convention)
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import seekpath

from qm_wannier.io import HRData, WoutData, configure_logging, read_hr_dat

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Default sensible plotting/sampling parameters.
DEFAULT_ENERGY_LIMITS: tuple[float, float] = (-4.0, 4.0)
"""Default y-axis energy window ``(emin, emax)`` in **eV**."""

DEFAULT_NUM_TICKS: int = 50
"""Default number of k-point subdivisions along the reference high-symmetry leg."""

# Target working-memory ceiling (bytes) per chunk during vectorized H(k) diagonalization.
_TARGET_CHUNK_BYTES: int = 64 * 1024 * 1024

# Canonical lowercase forms recognized as the Gamma point (0, 0, 0).
_GAMMA_ALIASES: frozenset[str] = frozenset(
    {
        "g",
        "gm",
        "gamma",
        r"\gamma",
        "γ",
        "Γ",
    }
)


class BandsError(Exception):
    """Raised on invalid band-structure configuration or workflow inputs."""


@dataclass(frozen=True)
class HighSymmetryPoint:
    """Single resolved high-symmetry k-point in reciprocal space.

    Attributes:
        label: Label as provided by the user (e.g. ``"G"``, ``"Gamma"``, ``"Z"``).
        seekpath_label: Canonical SeeK-path key (e.g. ``"GAMMA"``, ``"Z"``).
        frac_coords: Fractional coordinates in the original Wannier90 reciprocal
            lattice basis, shape ``(3,)``.
        cart_coords: Cartesian wavevector in **Å^-1** (Wannier90 :math:`2\\pi`
            convention, original crystal frame), shape ``(3,)``.
    """

    label: str
    seekpath_label: str
    frac_coords: np.ndarray
    cart_coords: np.ndarray


@dataclass
class ResolvedKPath:
    """High-symmetry k-point path resolved against crystal symmetry via ``seekpath``."""

    segments: list[list[HighSymmetryPoint]]
    spacegroup_international: str
    spacegroup_number: int
    bravais_lattice_extended: str
    available_points: dict[str, np.ndarray]


@dataclass
class BandStructureResult:
    """Calculated tight-binding band structure along a k-point path.

    Attributes:
        k_frac: Fractional reciprocal coordinates along the path, shape ``(N_k, 3)``.
        k_cart: Cartesian wavevectors in **Å^-1**, shape ``(N_k, 3)``.
        k_dist: Cumulative reciprocal path distance in **Å^-1**, shape ``(N_k,)``.
        energies: Raw band eigenvalues in **eV**, shape ``(N_k, num_wann)``,
            sorted ascending at each k-point.
        fermi_energy: Fermi energy in **eV** (``0.0`` when unavailable).
        fermi_energy_known: ``True`` if ``fermi_energy`` was supplied explicitly
            or parsed from ``.wout``; ``False`` if defaulted to ``0.0`` eV.
        tick_positions: Path coordinates (in **Å^-1**) of high-symmetry points.
        tick_labels: Display labels for matplotlib x-axis ticks.
        segment_slices: Contiguous slices of ``k_dist`` / ``energies`` per
            connected k-path segment (prevents spurious lines across breaks).
    """

    k_frac: np.ndarray
    k_cart: np.ndarray
    k_dist: np.ndarray
    energies: np.ndarray
    fermi_energy: float
    fermi_energy_known: bool
    tick_positions: list[float]
    tick_labels: list[str]
    segment_slices: list[slice]

    @property
    def energies_relative(self) -> np.ndarray:
        """Return energies shifted by ``fermi_energy`` (i.e. :math:`E - E_F`) in **eV**."""
        return self.energies - self.fermi_energy


def parse_kpath_spec(raw: str | Sequence[str]) -> list[list[str]]:
    """Parse a high-symmetry k-point path specification into segments.

    Supported formats:
        - Single continuous path: ``"G-X-L"`` -> ``[["G", "X", "L"]]``
        - Full symbol names: ``"Gamma-X-M"`` -> ``[["Gamma", "X", "M"]]``
        - Disconnected segments separated by whitespace (single string or token
          sequence): ``"G-X-M G-Y-N"`` -> ``[["G", "X", "M"], ["G", "Y", "N"]]``

    Raises:
        BandsError: If the specification is empty or any segment contains fewer
            than two high-symmetry point labels.
    """
    joined = raw if isinstance(raw, str) else " ".join(raw)
    raw_segments = joined.strip().split()
    if not raw_segments:
        raise BandsError("Empty high-symmetry k-point path specification.")

    segments: list[list[str]] = []
    for seg in raw_segments:
        labels = [tok.strip() for tok in seg.split("-") if tok.strip()]
        if len(labels) < 2:
            raise BandsError(
                f"Invalid k-path segment {seg!r}: expected at least two "
                "high-symmetry points separated by '-' (e.g., 'G-X-M')."
            )
        segments.append(labels)
    return segments


def _is_gamma_alias(label: str) -> bool:
    """Return ``True`` if ``label`` refers to the Gamma point."""
    stripped = label.strip().strip("$").strip()
    return stripped in _GAMMA_ALIASES or stripped.lower() in _GAMMA_ALIASES


def _format_display_label(point: HighSymmetryPoint) -> str:
    """Format a high-symmetry point label cleanly for matplotlib x-axis ticks."""
    if _is_gamma_alias(point.label) or point.seekpath_label.upper() in ("GAMMA", "GM"):
        return r"$\Gamma$"
    if "_" in point.seekpath_label:
        base, sub = point.seekpath_label.split("_", 1)
        return rf"$\mathrm{{{base}}}_{{{sub}}}$"
    return point.seekpath_label


def normalize_kpoint_label(
    label: str,
    available_points: Mapping[str, Any],
    *,
    context: str = "",
) -> str:
    """Map a user k-point label to the matching SeeK-path key.

    Gamma aliases (``G``, ``GM``, ``Gamma``, ``GAMMA``, ``$\\Gamma$``,
    ``\\Gamma``, ``Γ``) are mapped to SeeK-path's Gamma key (``"GAMMA"`` or
    ``"GM"``). All other labels follow SeeK-path's uppercase convention; if an
    alphanumeric label like ``Y2`` or ``SIGMA0`` fails direct lookup, ``_`` is
    inserted before the digit (``Y_2``, ``SIGMA_0``) and retried automatically.

    Raises:
        BandsError: If the label does not exist in ``available_points``.
    """
    upper_lookup = {k.upper(): k for k in available_points}

    if _is_gamma_alias(label):
        for gamma_key in ("GAMMA", "GM"):
            if gamma_key in upper_lookup:
                return upper_lookup[gamma_key]

    candidate = label.strip().upper()
    if candidate in upper_lookup:
        return upper_lookup[candidate]

    # Retry inserting '_' between a letter and trailing digit (e.g., Y2 -> Y_2, SIGMA0 -> SIGMA_0).
    if re.search(r"[A-Z]\d", candidate):
        underscored = re.sub(r"([A-Z])(\d)", r"\1_\2", candidate)
        if underscored in upper_lookup:
            return upper_lookup[underscored]

    valid = ", ".join(sorted(available_points))
    ctx = f" for {context}" if context else ""
    raise BandsError(
        f"Unknown high-symmetry k-point {label!r}{ctx}. "
        f"Available SeeK-path points: {valid}."
    )


def resolve_kpath_with_seekpath(
    wout: WoutData,
    kpath_segments: Sequence[Sequence[str]],
    *,
    symprec: float = 1e-5,
    verbosity: int = 0,
    logger: logging.Logger | None = None,
) -> ResolvedKPath:
    """Resolve high-symmetry k-point labels into reciprocal-space coordinates via ``seekpath``.

    SeeK-path returns high-symmetry points in its standardized primitive
    reciprocal basis. This function rotates and transforms every k-point back
    into the **original Wannier90 reciprocal-lattice basis** so the resulting
    fractional coordinates can be used directly in Fourier sums with
    ``seedname_hr.dat``:

    .. math::

        \\mathbf{k}_{\\text{cart, orig}} = \\mathbf{k}_{\\text{prim}} \\mathbf{B}_{\\text{prim}} \\mathbf{R},
        \\qquad
        \\mathbf{k}_{\\text{frac, orig}} = \\frac{1}{2\\pi} \\mathbf{k}_{\\text{cart, orig}} \\mathbf{A}_{\\text{orig}}^T

    Logs the detected space group and all resolved high-symmetry coordinates at
    ``INFO`` level (``-v``).
    """
    log = configure_logging(verbosity, logger=logger)

    if wout.lattice_vectors is None or not wout.atoms:
        raise BandsError(
            "Crystal lattice vectors and atomic positions from .wout are required "
            "to resolve high-symmetry k-points with seekpath."
        )

    cell = np.asarray(wout.lattice_vectors, dtype=np.float64)
    positions = np.vstack([atom.frac_coords for atom in wout.atoms]).astype(np.float64)
    species_map: dict[str, int] = {}
    numbers = [species_map.setdefault(atom.symbol, len(species_map) + 1) for atom in wout.atoms]

    sp_data = seekpath.get_path((cell, positions, numbers), symprec=symprec)
    b_prim = np.asarray(sp_data["reciprocal_primitive_lattice"], dtype=np.float64)
    rot_mat = np.asarray(sp_data["rotation_matrix"], dtype=np.float64)

    sg_intl = str(sp_data["spacegroup_international"])
    sg_num = int(sp_data["spacegroup_number"])
    bravais_ext = str(sp_data["bravais_lattice_extended"])
    context = f"space group {sg_intl} (#{sg_num}, Bravais lattice {bravais_ext})"

    # Transform all SeeK-path point_coords into original Wannier90 reciprocal basis.
    available_frac: dict[str, np.ndarray] = {}
    available_cart: dict[str, np.ndarray] = {}
    for key, k_prim_raw in sp_data["point_coords"].items():
        k_prim = np.asarray(k_prim_raw, dtype=np.float64)
        k_cart = k_prim @ b_prim @ rot_mat
        k_frac = (k_cart @ cell.T) / (2.0 * np.pi)
        # Clean -0.0 floating-point noise for readable logs.
        k_frac = np.where(np.abs(k_frac) < 1e-12, 0.0, k_frac)
        k_cart = np.where(np.abs(k_cart) < 1e-12, 0.0, k_cart)
        available_frac[key] = k_frac
        available_cart[key] = k_cart

    log.info(
        "SeeK-path symmetry: %s (#%d), Bravais lattice=%s, available points=%s",
        sg_intl,
        sg_num,
        bravais_ext,
        ", ".join(sorted(available_frac)),
    )

    resolved_segments: list[list[HighSymmetryPoint]] = []
    for seg_idx, segment in enumerate(kpath_segments, start=1):
        resolved_seg: list[HighSymmetryPoint] = []
        log.info("Resolved k-path segment %d (%s):", seg_idx, "-".join(segment))
        for raw_label in segment:
            sp_key = normalize_kpoint_label(raw_label, available_frac, context=context)
            pt = HighSymmetryPoint(
                label=raw_label,
                seekpath_label=sp_key,
                frac_coords=available_frac[sp_key].copy(),
                cart_coords=available_cart[sp_key].copy(),
            )
            resolved_seg.append(pt)
            log.info(
                "  %-8s (%-7s) | frac=(%9.5f, %9.5f, %9.5f) | cart=(%9.5f, %9.5f, %9.5f) Ang^-1",
                pt.label,
                pt.seekpath_label,
                pt.frac_coords[0],
                pt.frac_coords[1],
                pt.frac_coords[2],
                pt.cart_coords[0],
                pt.cart_coords[1],
                pt.cart_coords[2],
            )
        resolved_segments.append(resolved_seg)

    return ResolvedKPath(
        segments=resolved_segments,
        spacegroup_international=sg_intl,
        spacegroup_number=sg_num,
        bravais_lattice_extended=bravais_ext,
        available_points=available_frac,
    )


def build_kpath_mesh(
    resolved_kpath: ResolvedKPath,
    num_ticks: int = DEFAULT_NUM_TICKS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], list[str], list[slice]]:
    """Interpolate a dense k-point mesh along ``resolved_kpath`` with uniform :math:`\\Delta k`.

    The first non-zero leg receives ``num_ticks`` intervals (``num_ticks + 1``
    points); every subsequent leg is scaled proportionally to its Cartesian
    reciprocal length (at least 2 intervals per leg) to maintain uniform spacing
    in **Å^-1** across the band structure.

    Disconnected segments share the same x-axis position at the break (labeled
    ``"A|B"``) while being tracked via separate ``segment_slices`` so plotters
    never draw a connecting line across the discontinuity.
    """
    if num_ticks <= 0:
        raise BandsError(f"num_ticks must be positive, got {num_ticks}.")

    # Determine reference leg length from the first non-zero leg.
    ref_len: float | None = None
    for seg in resolved_kpath.segments:
        for p0, p1 in zip(seg[:-1], seg[1:]):
            leg_len = float(np.linalg.norm(p1.cart_coords - p0.cart_coords))
            if leg_len > 1e-12:
                ref_len = leg_len
                break
        if ref_len is not None:
            break
    if ref_len is None:
        raise BandsError("All high-symmetry k-path legs have zero length.")

    k_frac_parts: list[np.ndarray] = []
    k_cart_parts: list[np.ndarray] = []
    k_dist_parts: list[np.ndarray] = []
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    segment_slices: list[slice] = []

    cum_dist = 0.0
    total_pts = 0

    for seg_idx, seg in enumerate(resolved_kpath.segments):
        seg_start_idx = total_pts
        start_label = _format_display_label(seg[0])

        if seg_idx == 0:
            tick_positions.append(cum_dist)
            tick_labels.append(start_label)
        else:
            # Disconnected jump at the same x-coordinate: combine labels "Prev|Next".
            tick_labels[-1] = f"{tick_labels[-1]}|{start_label}"

        for leg_idx, (p0, p1) in enumerate(zip(seg[:-1], seg[1:])):
            leg_len = float(np.linalg.norm(p1.cart_coords - p0.cart_coords))
            n_steps = max(2, int(round(num_ticks * (leg_len / ref_len)))) if leg_len > 1e-12 else 1

            # Avoid duplicating the shared interior vertex between consecutive legs.
            t = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
            if leg_idx > 0:
                t = t[1:]

            leg_frac = p0.frac_coords[np.newaxis, :] + t[:, np.newaxis] * (
                p1.frac_coords - p0.frac_coords
            )[np.newaxis, :]
            leg_cart = p0.cart_coords[np.newaxis, :] + t[:, np.newaxis] * (
                p1.cart_coords - p0.cart_coords
            )[np.newaxis, :]
            leg_dist = cum_dist + t * leg_len

            k_frac_parts.append(leg_frac)
            k_cart_parts.append(leg_cart)
            k_dist_parts.append(leg_dist)
            total_pts += len(t)

            cum_dist += leg_len
            tick_positions.append(cum_dist)
            tick_labels.append(_format_display_label(p1))

        segment_slices.append(slice(seg_start_idx, total_pts))

    return (
        np.vstack(k_frac_parts),
        np.vstack(k_cart_parts),
        np.concatenate(k_dist_parts),
        tick_positions,
        tick_labels,
        segment_slices,
    )


def diagonalize_hr_kpoints(
    hr: HRData,
    k_frac: np.ndarray,
    *,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Compute tight-binding eigenvalues :math:`E_n(\\mathbf{k})` in **eV** (vectorized & chunked).

    Evaluates:

    .. math::

        H_{mn}(\\mathbf{k}) = \\sum_{\\mathbf{R}} \\frac{H_{mn}(\\mathbf{R})}{g(\\mathbf{R})} e^{i 2\\pi \\mathbf{k} \\cdot \\mathbf{R}}

    using BLAS ``zgemm`` matrix multiplication for the Fourier sum and batched
    LAPACK ``np.linalg.eigvalsh`` for Hermitian diagonalization. Processing in
    memory-bounded k-point chunks keeps peak RAM controlled even for large
    Wannier manifolds (:math:`N_W \\gtrsim 100`) and dense k-meshes.

    Args:
        hr: Real-space Hamiltonian loaded via :func:`qm_wannier.io.read_hr_dat`.
        k_frac: Fractional k-points, shape ``(N_k, 3)``.
        chunk_size: Optional number of k-points per BLAS/LAPACK batch. When
            omitted, chosen automatically to keep the per-chunk Hamiltonian
            buffer under ~64 MB.

    Returns:
        Real eigenvalues array of shape ``(N_k, hr.num_wann)`` in **eV**,
        sorted ascending per k-point.
    """
    k_arr = np.asarray(k_frac, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise BandsError(f"k_frac must have shape (N_k, 3), got {k_arr.shape}.")

    n_k = k_arr.shape[0]
    nw = hr.num_wann
    if n_k == 0:
        return np.empty((0, nw), dtype=np.float64)

    # Use weighted hoppings H(R)/g(R) regardless of how hr was loaded.
    h_r_flat = np.ascontiguousarray(
        hr.weighted_hoppings.reshape(hr.nrpts, nw * nw),
        dtype=np.complex128,
    )
    r_vecs_t = np.ascontiguousarray(hr.r_vectors.T, dtype=np.float64)  # (3, nrpts)

    if chunk_size is None:
        bytes_per_k = max(1, (nw * nw + hr.nrpts) * 16)
        chunk_size = max(1, min(n_k, _TARGET_CHUNK_BYTES // bytes_per_k))
    elif chunk_size <= 0:
        raise BandsError(f"chunk_size must be positive, got {chunk_size}.")

    eigenvalues = np.empty((n_k, nw), dtype=np.float64)
    two_pi = 2.0 * np.pi

    for start in range(0, n_k, chunk_size):
        stop = min(start + chunk_size, n_k)
        k_chunk = k_arr[start:stop]  # (K_c, 3)

        # Compute exp(i 2 pi k . R) directly into real/imag parts (avoids temp complex alloc).
        angles = two_pi * (k_chunk @ r_vecs_t)  # (K_c, nrpts)
        phases = np.empty(angles.shape, dtype=np.complex128)
        np.cos(angles, out=phases.real)
        np.sin(angles, out=phases.imag)

        # BLAS zgemm: (K_c, nrpts) @ (nrpts, nw^2) -> (K_c, nw, nw)
        h_k = (phases @ h_r_flat).reshape(stop - start, nw, nw)
        # Symmetrize to cancel any sub-ulp asymmetry before batched Hermitian eigvalsh.
        h_k = 0.5 * (h_k + h_k.conj().swapaxes(-1, -2))
        eigenvalues[start:stop] = np.linalg.eigvalsh(h_k)

    return eigenvalues


def resolve_fermi_energy(
    config: BandPlotConfig,
    wout: WoutData | None = None,
    *,
    logger: logging.Logger | None = None,
) -> tuple[float, bool]:
    """Resolve the Fermi energy in **eV** with sensible fallback and user guidance.

    Precedence:
        1. Explicit ``config.fermi_energy`` (``--fermi`` / ``-f``).
        2. ``wout.fermi_energy`` if parsed from ``seedname.wout``.
        3. Fallback to ``0.0`` eV, emitting a ``WARNING`` explaining how to set it.

    Returns:
        Tuple ``(fermi_energy_eV, is_known)``.
    """
    log = configure_logging(config.verbosity, logger=logger)
    if config.fermi_energy is not None:
        log.info("Using explicit Fermi energy: %.6f eV", config.fermi_energy)
        return float(config.fermi_energy), True

    target_wout = wout if wout is not None else config.wout
    if target_wout is not None and target_wout.fermi_energy is not None:
        log.info(
            "Using Fermi energy from .wout (%s): %.6f eV",
            target_wout.source,
            target_wout.fermi_energy,
        )
        return float(target_wout.fermi_energy), True

    log.warning(
        "Fermi energy was not provided and is unavailable in .wout; "
        "defaulting to 0.0 eV (unshifted energies). "
        "Set it explicitly via '--fermi <E_F_eV>' (or '-f <E_F_eV>')."
    )
    return 0.0, False


def read_band_dat(path: str | Path) -> NoReturn:
    """Stub parser for Wannier90 ``seedname_band.dat`` files.

    Raises:
        NotImplementedError: Always raised until ``_band.dat`` parsing is implemented.
    """
    raise NotImplementedError(
        f"Parsing Wannier90 _band.dat files is not implemented yet (received: {path})."
    )


@dataclass
class BandPlotConfig:
    """Validated configuration for the ``bands`` calculation and plotting workflow.

    Units:
        - ``energy_limits``: ``(emin, emax)`` in **eV** (defaults to ``(-4.0, 4.0)`` eV when plotted).
        - ``fermi_energy``: Fermi level in **eV** (resolved from ``.wout`` or defaulted to ``0.0`` eV with warning).
        - ``num_ticks``: Number of k-point intervals along the reference leg (defaults to ``50``).
    """

    wout: WoutData | None = None
    hr_path: Path | None = None
    band_dat_path: Path | None = None
    kpath_raw: str | None = None
    kpath_segments: list[list[str]] | None = field(default=None, init=False)
    energy_limits: tuple[float, float] | None = None
    num_ticks: int | None = None
    fermi_energy: float | None = None
    divide_by_degeneracy: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate option combinations and physical constraints."""
        if self.hr_path is not None and self.band_dat_path is not None:
            raise BandsError(
                "Options --hr and --band-dat are mutually exclusive; provide only one."
            )
        if self.hr_path is None and self.band_dat_path is None:
            raise BandsError(
                "One of --hr (seedname_hr.dat) or --band-dat (seedname_band.dat) "
                "must be provided."
            )

        # Case 1: _hr.dat requires a high-symmetry k-point path.
        if self.hr_path is not None:
            if not self.kpath_raw or not self.kpath_raw.strip():
                raise BandsError(
                    "A high-symmetry k-point path (--kpath) is required when "
                    "computing bands from a _hr.dat file (e.g., --kpath 'G-X-M')."
                )
            self.kpath_segments = parse_kpath_spec(self.kpath_raw)

        # Case 2: _band.dat already contains k-points; reject --kpath explicitly.
        if self.band_dat_path is not None:
            if self.kpath_raw is not None and self.kpath_raw.strip():
                raise BandsError(
                    "A k-point path (--kpath) cannot be used together with a "
                    "_band.dat file; please remove the --kpath option."
                )
            self.kpath_segments = None

        if self.energy_limits is not None:
            emin, emax = self.energy_limits
            if emin >= emax:
                raise BandsError(
                    f"Invalid energy limits ({emin}, {emax}) eV: EMIN must be strictly less than EMAX."
                )

        if self.num_ticks is not None and self.num_ticks <= 0:
            raise BandsError(
                f"Invalid number of ticks ({self.num_ticks}): must be a positive integer."
            )


class BandStructureCalculator:
    """Vectorized tight-binding band-structure calculator from ``HRData`` and ``ResolvedKPath``."""

    def __init__(
        self,
        hr: HRData,
        config: BandPlotConfig,
        *,
        wout: WoutData | None = None,
        resolved_kpath: ResolvedKPath | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.hr = hr
        self.wout = wout if wout is not None else config.wout
        self.resolved_kpath = resolved_kpath
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)

    def run(self) -> BandStructureResult:
        """Build the k-point mesh and diagonalize :math:`H(\\mathbf{k})` across the path."""
        if self.resolved_kpath is None:
            raise BandsError(
                "BandStructureCalculator requires a ResolvedKPath (resolve via seekpath first)."
            )

        num_ticks = (
            self.config.num_ticks
            if self.config.num_ticks is not None
            else DEFAULT_NUM_TICKS
        )
        t0 = time.perf_counter()

        k_frac, k_cart, k_dist, tick_positions, tick_labels, segment_slices = (
            build_kpath_mesh(self.resolved_kpath, num_ticks=num_ticks)
        )
        energies = diagonalize_hr_kpoints(self.hr, k_frac)
        fermi_energy, fermi_known = resolve_fermi_energy(
            self.config,
            self.wout,
            logger=self.logger,
        )

        elapsed = time.perf_counter() - t0
        self.logger.info(
            "Computed bands: %d k-points x %d Wannier bands (nticks=%d, path=%.4f Ang^-1) in %.3f s "
            "[E_min=%.4f, E_max=%.4f eV].",
            k_frac.shape[0],
            self.hr.num_wann,
            num_ticks,
            float(k_dist[-1]),
            elapsed,
            float(np.min(energies)),
            float(np.max(energies)),
        )

        return BandStructureResult(
            k_frac=k_frac,
            k_cart=k_cart,
            k_dist=k_dist,
            energies=energies,
            fermi_energy=fermi_energy,
            fermi_energy_known=fermi_known,
            tick_positions=tick_positions,
            tick_labels=tick_labels,
            segment_slices=segment_slices,
        )


class BandStructurePlotter:
    """Matplotlib band-structure plotter."""

    def __init__(
        self,
        result: BandStructureResult,
        config: BandPlotConfig,
        *,
        wout: WoutData | None = None,
        resolved_kpath: ResolvedKPath | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.result = result
        self.config = config
        self.wout = wout if wout is not None else config.wout
        self.resolved_kpath = resolved_kpath
        self.logger = configure_logging(config.verbosity, logger=logger)

    def simplePlot(
        self,
        *,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render a clean electronic band-structure plot and display it via ``fig.show()``.

        When ``block=True`` (used by the standalone CLI), blocks via
        ``plt.show(block=True)`` so the plot window stays open until closed by the user.
        """
        import matplotlib.pyplot as plt

        emin, emax = (
            self.config.energy_limits
            if self.config.energy_limits is not None
            else DEFAULT_ENERGY_LIMITS
        )
        res = self.result
        y_bands = res.energies_relative

        fig, ax = plt.subplots(figsize=(7.5, 5.2))

        # Plot each connected segment separately so disconnected jumps don't connect.
        for seg_slice in res.segment_slices:
            ax.plot(
                res.k_dist[seg_slice],
                y_bands[seg_slice, :],
                color="#1f4e79",
                linewidth=1.1,
            )

        # Vertical high-symmetry guide lines (darker at disconnected segment breaks).
        for pos, lbl in zip(res.tick_positions, res.tick_labels):
            is_break = "|" in lbl
            ax.axvline(
                pos,
                color="black" if is_break else "0.55",
                linewidth=1.1 if is_break else 0.7,
                linestyle="-" if is_break else "--",
                alpha=0.85 if is_break else 0.7,
            )

        # Horizontal Fermi-level reference line at E - E_F = 0 eV.
        if res.fermi_energy_known:
            ax.axhline(0.0, color="crimson", linestyle="--", linewidth=0.9, alpha=0.85)

        ax.set_xticks(res.tick_positions)
        ax.set_xticklabels(res.tick_labels)
        ax.set_xlim(float(res.k_dist[0]), float(res.k_dist[-1]))
        ax.set_ylim(emin, emax)
        ax.set_ylabel(r"$E - E_F$ (eV)" if res.fermi_energy_known else r"$E$ (eV)")
        ax.set_xlabel("Wavevector")
        ax.tick_params(direction="in", top=True, right=True)

        if self.resolved_kpath is not None:
            ax.set_title(
                f"Band Structure ({self.resolved_kpath.spacegroup_international}, "
                f"{self.resolved_kpath.bravais_lattice_extended})"
            )

        fig.tight_layout()
        self.logger.info(
            "Prepared simplePlot (elim=(%.2f, %.2f) eV, E_F=%.4f eV [known=%s]).",
            emin,
            emax,
            res.fermi_energy,
            res.fermi_energy_known,
        )

        if show:
            fig.show()
            if block:
                plt.show(block=True)

        return fig, ax


def run_bands_workflow(
    config: BandPlotConfig,
    *,
    show: bool = True,
    block: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[BandStructureResult, Figure, Axes]:
    """Apply ``bands`` workflow rules, resolve k-path via ``seekpath``, diagonalize, and plot.

    Expects ``config.wout`` to have been parsed already by the caller (e.g., ``main``).

    - If ``config.band_dat_path`` is set (with no ``kpath``), dispatches to
      :func:`read_band_dat`, which currently raises :class:`NotImplementedError`.
    - If ``config.hr_path`` is set (with a valid ``kpath``), resolves the
      high-symmetry k-point labels via ``seekpath`` using ``config.wout``,
      loads ``_hr.dat``, validates ``num_wann`` against ``config.wout``,
      computes eigenvalues with :class:`BandStructureCalculator`, and renders
      them via :meth:`BandStructurePlotter.simplePlot`.
    """
    config.validate()
    log = configure_logging(config.verbosity, logger=logger)

    if config.band_dat_path is not None:
        read_band_dat(config.band_dat_path)

    resolved_kpath: ResolvedKPath | None = None
    if config.kpath_segments is not None:
        if config.wout is None:
            raise BandsError(
                "A parsed .wout file (crystal lattice and atoms) is required to "
                "resolve high-symmetry k-points with seekpath; provide --wout or "
                "run inside a directory containing a .wout file."
            )
        resolved_kpath = resolve_kpath_with_seekpath(
            config.wout,
            config.kpath_segments,
            verbosity=config.verbosity,
            logger=log,
        )

    assert config.hr_path is not None
    hr = read_hr_dat(
        config.hr_path,
        divide_by_degeneracy=config.divide_by_degeneracy,
        verbosity=config.verbosity,
        logger=log,
    )

    if (
        config.wout is not None
        and config.wout.num_wann is not None
        and config.wout.num_wann != hr.num_wann
    ):
        raise BandsError(
            f"Mismatch between .wout num_wann ({config.wout.num_wann}) and "
            f"_hr.dat num_wann ({hr.num_wann})."
        )

    calculator = BandStructureCalculator(
        hr,
        config,
        wout=config.wout,
        resolved_kpath=resolved_kpath,
        logger=log,
    )
    result = calculator.run()

    plotter = BandStructurePlotter(
        result,
        config,
        wout=config.wout,
        resolved_kpath=resolved_kpath,
        logger=log,
    )
    fig, ax = plotter.simplePlot(show=show, block=block)
    return result, fig, ax
