"""Band-structure calculation and plotting for ``qm-wannier``.

Provides :class:`BandsWorkflow` with a clean three-stage lifecycle designed for
both CLI and Python library usage without repeating expensive diagonalizations:

1. ``wf = BandsWorkflow(config)`` — validates structural configuration and loads
   ``seedname_hr.dat`` once.
2. ``result = wf.run(kpath=..., num_ticks=..., keep_eigenvectors=True)`` —
   resolves high-symmetry k-points via ``seekpath``, builds the k-mesh, and
   computes raw eigenvalues (and eigenvectors) stored on
   :class:`BandStructureResult`.
3. ``fig, ax = wf.plot(wf=..., elim=..., fermi_energy=..., cmap=..., clim=...)`` —
   reuses the diagonalized :class:`BandStructureResult` (never mutating raw
   ``energies``, ``k_frac``, or ``eigenvectors``) to compute derived projections
   (such as Wannier weights) and render plots repeatedly.

Units:
    - Energies (``energies``, ``energy_limits``, ``fermi_energy``): **eV**
    - Fractional reciprocal coordinates: dimensionless multiples of
      :math:`(\\mathbf{b}_1, \\mathbf{b}_2, \\mathbf{b}_3)`
    - Cartesian reciprocal coordinates and path distances: **Å^-1**
      (Wannier90 :math:`2\\pi` convention)
    - Wannier projection weights: dimensionless in :math:`[0, 1]`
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

from qm_wannier.io import HRData, SpinMetadata, WoutData, configure_logging, read_hr_dat

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Default sensible plotting/sampling parameters.
DEFAULT_ENERGY_LIMITS: tuple[float, float] = (-4.0, 4.0)
"""Default y-axis energy window ``(emin, emax)`` in **eV**."""

DEFAULT_NUM_TICKS: int = 50
"""Default number of k-point subdivisions along the reference high-symmetry leg."""

DEFAULT_COLORMAP: str = "viridis"
"""Default matplotlib colormap for Wannier-projected weighted band plots."""

DEFAULT_COLOR_LIMITS: tuple[float, float] = (0.0, 1.0)
"""Default color-scale limits ``(cmin, cmax)`` for Wannier projection weights."""

# Target working-memory ceiling (bytes) per chunk during vectorized H(k) diagonalization.
_TARGET_CHUNK_BYTES: int = 64 * 1024 * 1024

# Threshold (10 GiB) above which estimated Result memory triggers a WARNING instead of INFO.
MEMORY_WARN_THRESHOLD_BYTES: int = 10 * 1024**3

_UNSET: Any = object()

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


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into human-readable units (B, KB, MB, GB)."""
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def log_result_memory_estimate(
    label: str,
    *,
    n_k: int,
    num_wann: int,
    keep_eigenvectors: bool,
    has_weights: bool = False,
    has_velocity: bool = False,
    logger: logging.Logger,
) -> int:
    """Estimate and log RAM required by a Result container.

    Logs at ``INFO`` normally, and elevates to ``WARNING`` if estimated memory
    exceeds :data:`MEMORY_WARN_THRESHOLD_BYTES` (10 GiB).
    """
    base_bytes = n_k * (num_wann * 8 + 7 * 8)  # energies + k_frac/k_cart/k_dist
    evec_bytes = (n_k * num_wann * num_wann * 16) if keep_eigenvectors else 0
    derived_bytes = n_k * num_wann * 8 * (int(has_weights) + int(has_velocity))
    total_bytes = base_bytes + evec_bytes + derived_bytes

    if total_bytes >= MEMORY_WARN_THRESHOLD_BYTES:
        logger.warning(
            "Estimated memory for %s result (%d k-points, num_wann=%d, keep_eigenvectors=%s): "
            "%s (eigenvectors=%s) — exceeds 10 GB threshold; consider keep_eigenvectors=False "
            "or a coarser k-mesh.",
            label,
            n_k,
            num_wann,
            keep_eigenvectors,
            format_bytes(total_bytes),
            format_bytes(evec_bytes),
        )
    else:
        logger.info(
            "Estimated memory for %s result (%d k-points, num_wann=%d, keep_eigenvectors=%s): "
            "%s (eigenvectors=%s).",
            label,
            n_k,
            num_wann,
            keep_eigenvectors,
            format_bytes(total_bytes),
            format_bytes(evec_bytes),
        )
    return total_bytes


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

    Primary calculation attributes (``k_frac``, ``k_cart``, ``k_dist``,
    ``energies``, ``eigenvectors``, ``fermi_energy``) remain unshifted and are
    not mutated by plotting calls; derived projection caches (``weights``,
    ``wf_indices_0based``) may be updated during post-processing/plotting.

    Attributes:
        k_frac: Fractional reciprocal coordinates along the path, shape ``(N_k, 3)``.
        k_cart: Cartesian wavevectors in **Å^-1**, shape ``(N_k, 3)``.
        k_dist: Cumulative reciprocal path distance in **Å^-1**, shape ``(N_k,)``.
        energies: Raw unshifted band eigenvalues in **eV**, shape ``(N_k, num_wann)``,
            sorted ascending at each k-point.
        fermi_energy: Default Fermi energy in **eV** (``0.0`` when unavailable).
        fermi_energy_known: ``True`` if ``fermi_energy`` was supplied explicitly
            or parsed from ``.wout``; ``False`` if defaulted to ``0.0`` eV.
        tick_positions: Path coordinates (in **Å^-1**) of high-symmetry points.
        tick_labels: Display labels for matplotlib x-axis ticks.
        segment_slices: Contiguous slices of ``k_dist`` / ``energies`` per
            connected k-path segment (prevents spurious lines across breaks).
        eigenvectors: Optional complex eigenstates ``eigenvectors[k, i, n]``
            (``i`` = Wannier index, ``n`` = band index), shape
            ``(N_k, num_wann, num_wann)``, dtype ``complex128``.
        weights: Optional derived Wannier-projected weights
            :math:`w_n(\\mathbf{k}) = \\sum_{i \\in \\mathcal{S}} |c_{i,n}(\\mathbf{k})|^2`,
            shape ``(N_k, num_wann)``, dimensionless in ``[0, 1]``.
        wf_indices_0based: Optional sorted 0-based Python Wannier indices used to
            compute ``weights``.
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
    eigenvectors: np.ndarray | None = None
    weights: np.ndarray | None = None
    wf_indices_0based: tuple[int, ...] | None = None

    @property
    def energies_relative(self) -> np.ndarray:
        """Return derived energies shifted by ``fermi_energy`` (:math:`E - E_F`) in **eV**."""
        return self.energies - self.fermi_energy

    def shifted_energies(self, fermi_energy: float | None = None) -> np.ndarray:
        """Return a derived array of energies shifted by ``fermi_energy`` without mutating ``energies``."""
        ef = self.fermi_energy if fermi_energy is None else float(fermi_energy)
        return self.energies - ef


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


def parse_wf_indices(raw: str | Sequence[str | int]) -> tuple[int, ...]:
    """Parse user-supplied **1-based** Wannier function indices into a sorted unique tuple.

    Supported formats:
        - Space-separated tokens: ``["1", "2", "12"]`` or ``"1 2 12"``
        - Comma-separated values: ``"1,2,12"``
        - Inclusive ranges: ``"1-6"`` or ``"1-3,12"`` -> ``(1, 2, 3, 12)``
        - Integer sequence: ``[1, 2, 12]``

    Returns:
        Sorted tuple of unique 1-based Wannier function indices (all ``>= 1``).

    Raises:
        BandsError: If the input is empty, non-integer, reversed range, or ``< 1``.
    """
    if isinstance(raw, str):
        tokens = re.split(r"[\s,]+", raw.strip())
    else:
        tokens = []
        for item in raw:
            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                tokens.append(str(int(item)))
            else:
                tokens.extend(re.split(r"[\s,]+", str(item).strip()))

    tokens = [tok for tok in tokens if tok]
    if not tokens:
        raise BandsError("Empty Wannier function selection (--wf).")

    parsed: list[int] = []
    for tok in tokens:
        if "-" in tok and not tok.startswith("-"):
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise BandsError(
                    f"Invalid Wannier function range {tok!r} in --wf (expected e.g. '1-6')."
                )
            try:
                lo, hi = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise BandsError(
                    f"Non-integer Wannier function range {tok!r} in --wf."
                ) from exc
            if lo < 1 or hi < 1:
                raise BandsError(
                    f"Wannier function indices (--wf) are 1-based and must be >= 1; got {tok!r}."
                )
            if lo > hi:
                raise BandsError(
                    f"Invalid descending Wannier function range {tok!r} in --wf."
                )
            parsed.extend(range(lo, hi + 1))
        else:
            try:
                val = int(tok)
            except ValueError as exc:
                raise BandsError(
                    f"Non-integer Wannier function index {tok!r} in --wf."
                ) from exc
            if val < 1:
                raise BandsError(
                    f"Wannier function indices (--wf) are 1-based and must be >= 1; got {val}."
                )
            parsed.append(val)

    return tuple(sorted(set(parsed)))


def compute_weights_from_eigenvectors(
    eigenvectors: np.ndarray,
    wf_indices_0based: Sequence[int],
) -> np.ndarray:
    """Compute Wannier projection weights from stored eigenvectors without re-diagonalizing.

    Works on both 1D band eigenvectors ``(..., num_wann, num_wann)`` (e.g.
    ``(N_k, N_W, N_W)`` or ``(ny, nx, N_W, N_W)``), where axis ``-2`` is the
    Wannier function index and axis ``-1`` is the band index.
    """
    wf_idx_arr = np.asarray(wf_indices_0based, dtype=np.int64)
    if wf_idx_arr.size == 0:
        raise BandsError("wf_indices_0based cannot be empty.")
    nw = eigenvectors.shape[-2]
    if np.any(wf_idx_arr < 0) or np.any(wf_idx_arr >= nw):
        raise BandsError(
            f"0-based Wannier indices {wf_idx_arr.tolist()} out of range 0..{nw - 1}."
        )
    sub = eigenvectors[..., wf_idx_arr, :]
    return np.sum(sub.real * sub.real + sub.imag * sub.imag, axis=-2)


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

    Rotates and transforms every k-point from SeeK-path's standardized primitive
    reciprocal basis back into the **original Wannier90 reciprocal-lattice basis**:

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
    """Interpolate a dense k-point mesh along ``resolved_kpath`` with uniform :math:`\\Delta k`."""
    if num_ticks <= 0:
        raise BandsError(f"num_ticks must be positive, got {num_ticks}.")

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
            tick_labels[-1] = f"{tick_labels[-1]}|{start_label}"

        for leg_idx, (p0, p1) in enumerate(zip(seg[:-1], seg[1:])):
            leg_len = float(np.linalg.norm(p1.cart_coords - p0.cart_coords))
            n_steps = max(2, int(round(num_ticks * (leg_len / ref_len)))) if leg_len > 1e-12 else 1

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


def solve_hr_kpoints(
    hr: HRData,
    k_frac: np.ndarray,
    *,
    wf_indices_0based: Sequence[int] | None = None,
    keep_eigenvectors: bool = False,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Diagonalize :math:`H(\\mathbf{k})` across ``k_frac``, optionally returning weights and/or eigenvectors.

    Uses BLAS ``zgemm`` for the Fourier sum and batched LAPACK ``eigvalsh``
    (when neither weights nor eigenvectors are requested) or ``eigh``.

    Returns:
        Tuple ``(eigenvalues, weights, eigenvectors)`` where:
            - ``eigenvalues``: shape ``(N_k, num_wann)`` in **eV**
            - ``weights``: shape ``(N_k, num_wann)`` or ``None``
            - ``eigenvectors``: shape ``(N_k, num_wann, num_wann)`` or ``None``
    """
    k_arr = np.asarray(k_frac, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise BandsError(f"k_frac must have shape (N_k, 3), got {k_arr.shape}.")

    n_k = k_arr.shape[0]
    nw = hr.num_wann

    wf_idx_arr: np.ndarray | None = None
    if wf_indices_0based is not None:
        wf_idx_arr = np.asarray(wf_indices_0based, dtype=np.int64)
        if wf_idx_arr.size == 0:
            raise BandsError("wf_indices_0based cannot be empty.")
        if np.any(wf_idx_arr < 0) or np.any(wf_idx_arr >= nw):
            raise BandsError(
                f"0-based Wannier indices {wf_idx_arr.tolist()} out of range 0..{nw - 1}."
            )

    need_eigh = (wf_idx_arr is not None) or keep_eigenvectors

    if n_k == 0:
        empty_e = np.empty((0, nw), dtype=np.float64)
        empty_w = empty_e.copy() if wf_idx_arr is not None else None
        empty_v = np.empty((0, nw, nw), dtype=np.complex128) if keep_eigenvectors else None
        return empty_e, empty_w, empty_v

    h_r_flat = np.ascontiguousarray(
        hr.weighted_hoppings.reshape(hr.nrpts, nw * nw),
        dtype=np.complex128,
    )
    r_vecs_t = np.ascontiguousarray(hr.r_vectors.T, dtype=np.float64)  # (3, nrpts)

    if chunk_size is None:
        factor = 32 if need_eigh else 16
        bytes_per_k = max(1, (nw * nw + hr.nrpts) * factor)
        chunk_size = max(1, min(n_k, _TARGET_CHUNK_BYTES // bytes_per_k))
    elif chunk_size <= 0:
        raise BandsError(f"chunk_size must be positive, got {chunk_size}.")

    eigenvalues = np.empty((n_k, nw), dtype=np.float64)
    weights = np.empty((n_k, nw), dtype=np.float64) if wf_idx_arr is not None else None
    eigenvectors = (
        np.empty((n_k, nw, nw), dtype=np.complex128) if keep_eigenvectors else None
    )
    two_pi = 2.0 * np.pi

    for start in range(0, n_k, chunk_size):
        stop = min(start + chunk_size, n_k)
        k_chunk = k_arr[start:stop]

        angles = two_pi * (k_chunk @ r_vecs_t)  # (K_c, nrpts)
        phases = np.empty(angles.shape, dtype=np.complex128)
        np.cos(angles, out=phases.real)
        np.sin(angles, out=phases.imag)

        h_k = (phases @ h_r_flat).reshape(stop - start, nw, nw)
        h_k = 0.5 * (h_k + h_k.conj().swapaxes(-1, -2))

        if not need_eigh:
            eigenvalues[start:stop] = np.linalg.eigvalsh(h_k)
        else:
            evals_c, evecs_c = np.linalg.eigh(h_k)
            eigenvalues[start:stop] = evals_c
            if eigenvectors is not None:
                eigenvectors[start:stop] = evecs_c
            if wf_idx_arr is not None:
                sub = evecs_c[:, wf_idx_arr, :]
                assert weights is not None
                weights[start:stop] = np.sum(
                    sub.real * sub.real + sub.imag * sub.imag,
                    axis=1,
                )

    return eigenvalues, weights, eigenvectors


def compute_hr_bands_and_weights(
    hr: HRData,
    k_frac: np.ndarray,
    *,
    wf_indices_0based: Sequence[int] | None = None,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute tight-binding eigenvalues (eV) and optional Wannier-projected weights."""
    eigenvalues, weights, _ = solve_hr_kpoints(
        hr,
        k_frac,
        wf_indices_0based=wf_indices_0based,
        keep_eigenvectors=False,
        chunk_size=chunk_size,
    )
    return eigenvalues, weights


def diagonalize_hr_kpoints(
    hr: HRData,
    k_frac: np.ndarray,
    *,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Compute tight-binding eigenvalues :math:`E_n(\\mathbf{k})` in **eV** (vectorized & chunked)."""
    eigenvalues, _, _ = solve_hr_kpoints(
        hr,
        k_frac,
        wf_indices_0based=None,
        keep_eigenvectors=False,
        chunk_size=chunk_size,
    )
    return eigenvalues


def resolve_fermi_energy(
    config: BandPlotConfig,
    wout: WoutData | None = None,
    *,
    logger: logging.Logger | None = None,
) -> tuple[float, bool]:
    """Resolve the Fermi energy in **eV** with sensible fallback and user guidance."""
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
    """Configuration for the ``bands`` calculation and plotting workflow.

    Structural option conflicts (such as providing both ``--hr`` and
    ``--band-dat``, or combining ``--band-dat`` with ``--kpath``) are validated
    immediately in ``__post_init__``. Requiring ``kpath`` for ``--hr`` is
    deferred to :meth:`validate(require_kpath=True)` inside
    :meth:`BandsWorkflow.run`, allowing library users to supply or change
    ``kpath`` at ``.run()`` time.
    """

    wout: WoutData | None = None
    spin_metadata: SpinMetadata | None = None
    hr_path: Path | None = None
    band_dat_path: Path | None = None
    kpath_raw: str | None = None
    kpath_segments: list[list[str]] | None = field(default=None, init=False)
    energy_limits: tuple[float, float] | None = None
    num_ticks: int | None = None
    fermi_energy: float | None = None
    wf_raw: str | Sequence[str | int] | None = None
    wf_indices_1based: tuple[int, ...] | None = field(default=None, init=False)
    colormap: str | None = None
    color_limits: tuple[float, float] | None = None
    savefig: Path | None = None
    divide_by_degeneracy: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        self.validate(require_kpath=False)

    @property
    def wf_indices_0based(self) -> tuple[int, ...] | None:
        """Return 0-based Python Wannier indices corresponding to ``wf_indices_1based``."""
        if self.wf_indices_1based is None:
            return None
        return tuple(idx - 1 for idx in self.wf_indices_1based)

    def validate(self, *, require_kpath: bool = False) -> None:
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

        # Case 1: _hr.dat requires a high-symmetry k-point path (enforced at run time).
        if self.hr_path is not None:
            if self.kpath_raw is not None and self.kpath_raw.strip():
                self.kpath_segments = parse_kpath_spec(self.kpath_raw)
            else:
                self.kpath_segments = None
                if require_kpath:
                    raise BandsError(
                        "A high-symmetry k-point path (--kpath) is required when "
                        "computing bands from a _hr.dat file (e.g., --kpath 'G-X-M')."
                    )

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

        if self.wf_raw is not None:
            self.wf_indices_1based = parse_wf_indices(self.wf_raw)
        else:
            self.wf_indices_1based = None

        if self.color_limits is not None:
            cmin, cmax = self.color_limits
            if cmin >= cmax:
                raise BandsError(
                    f"Invalid color limits ({cmin}, {cmax}): CMIN must be strictly less than CMAX."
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

    def run(self, *, keep_eigenvectors: bool = True) -> BandStructureResult:
        """Build the k-point mesh and diagonalize :math:`H(\\mathbf{k})` across the path."""
        if self.resolved_kpath is None:
            raise BandsError(
                "BandStructureCalculator requires a ResolvedKPath (resolve via seekpath first)."
            )

        wf_1based = self.config.wf_indices_1based
        wf_0based = self.config.wf_indices_0based
        if wf_1based is not None:
            assert wf_0based is not None
            if wf_1based[-1] > self.hr.num_wann:
                raise BandsError(
                    f"Wannier function index {wf_1based[-1]} exceeds num_wann={self.hr.num_wann} "
                    f"(valid 1-based range: 1..{self.hr.num_wann})."
                )
            if self.config.verbosity >= 0:
                print(
                    f"Wannier functions (1-based -> 0-based Python): "
                    f"{list(wf_1based)} -> {list(wf_0based)}"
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
        log_result_memory_estimate(
            "bands",
            n_k=k_frac.shape[0],
            num_wann=self.hr.num_wann,
            keep_eigenvectors=keep_eigenvectors,
            has_weights=(wf_0based is not None),
            logger=self.logger,
        )

        energies, weights, eigenvectors = solve_hr_kpoints(
            self.hr,
            k_frac,
            wf_indices_0based=wf_0based,
            keep_eigenvectors=keep_eigenvectors,
        )
        fermi_energy, fermi_known = resolve_fermi_energy(
            self.config,
            self.wout,
            logger=self.logger,
        )

        elapsed = time.perf_counter() - t0
        self.logger.info(
            "Computed bands: %d k-points x %d Wannier bands (nticks=%d, path=%.4f Ang^-1, "
            "weighted=%s, keep_eigenvectors=%s) in %.3f s [E_min=%.4f, E_max=%.4f eV].",
            k_frac.shape[0],
            self.hr.num_wann,
            num_ticks,
            float(k_dist[-1]),
            weights is not None,
            keep_eigenvectors,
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
            eigenvectors=eigenvectors,
            weights=weights,
            wf_indices_0based=wf_0based,
        )


class BandStructurePlotter:
    """Matplotlib band-structure plotter supporting plain and Wannier-weighted bands.

    Never mutates ``result.energies``, ``result.k_frac``, ``result.eigenvectors``,
    or ``result.fermi_energy``; any energy shift is computed as a derived array.
    """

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

    def _effective_fermi(
        self, fermi_energy: float | None
    ) -> tuple[float, bool]:
        """Resolve plot-time Fermi shift without mutating ``self.result``."""
        if fermi_energy is not None:
            return float(fermi_energy), True
        return self.result.fermi_energy, self.result.fermi_energy_known

    def _decorate_axes(
        self,
        ax: Axes,
        *,
        emin: float,
        emax: float,
        fermi_known: bool,
    ) -> None:
        """Apply shared high-symmetry guides, Fermi line, limits, ticks, and labels."""
        res = self.result
        for pos, lbl in zip(res.tick_positions, res.tick_labels):
            is_break = "|" in lbl
            ax.axvline(
                pos,
                color="black" if is_break else "0.55",
                linewidth=1.1 if is_break else 0.7,
                linestyle="-" if is_break else "--",
                alpha=0.85 if is_break else 0.7,
            )

        if fermi_known:
            ax.axhline(0.0, color="crimson", linestyle="--", linewidth=0.9, alpha=0.85)

        ax.set_xticks(res.tick_positions)
        ax.set_xticklabels(res.tick_labels)
        ax.set_xlim(float(res.k_dist[0]), float(res.k_dist[-1]))
        ax.set_ylim(emin, emax)
        ax.set_ylabel(r"$E - E_F$ (eV)" if fermi_known else r"$E$ (eV)")
        ax.set_xlabel("Wavevector")
        ax.tick_params(direction="in", top=True, right=True)

        if self.resolved_kpath is not None:
            ax.set_title(
                f"Band Structure ({self.resolved_kpath.spacegroup_international}, "
                f"{self.resolved_kpath.bravais_lattice_extended})"
            )

    def _finalize_figure(
        self,
        fig: Figure,
        *,
        savefig: Path | None,
        show: bool,
        block: bool,
    ) -> None:
        """Save figure to ``savefig`` if given, otherwise display via ``fig.show()``."""
        import matplotlib.pyplot as plt

        if savefig is not None:
            out_path = Path(savefig)
            if out_path.parent and not out_path.parent.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
            self.logger.info("Saved band-structure figure to: %s", out_path)
            plt.close(fig)
            return

        if show:
            fig.show()
            if block:
                plt.show(block=True)

    def simplePlot(
        self,
        *,
        energy_limits: tuple[float, float] | None = None,
        fermi_energy: float | None = None,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render a plain electronic band-structure plot, saving or displaying it."""
        import matplotlib.pyplot as plt

        elim = energy_limits if energy_limits is not None else self.config.energy_limits
        emin, emax = elim if elim is not None else DEFAULT_ENERGY_LIMITS
        ef, ef_known = self._effective_fermi(fermi_energy)
        out_path = savefig if savefig is not None else self.config.savefig

        res = self.result
        y_bands = res.shifted_energies(ef)

        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        for seg_slice in res.segment_slices:
            ax.plot(
                res.k_dist[seg_slice],
                y_bands[seg_slice, :],
                color="#1f4e79",
                linewidth=1.1,
            )

        self._decorate_axes(ax, emin=emin, emax=emax, fermi_known=ef_known)
        fig.tight_layout()
        self.logger.info(
            "Prepared simplePlot (elim=(%.2f, %.2f) eV, E_F=%.4f eV [known=%s]).",
            emin,
            emax,
            ef,
            ef_known,
        )

        self._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax

    def weightedPlot(
        self,
        *,
        energy_limits: tuple[float, float] | None = None,
        fermi_energy: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        wf_indices_1based: tuple[int, ...] | None = None,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render a color-weighted band-structure plot mapped by Wannier orbital weight."""
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.colors import Normalize

        res = self.result
        if res.weights is None:
            raise BandsError(
                "weightedPlot requires Wannier-projected weights; specify --wf "
                "or compute weights in BandsWorkflow."
            )

        elim = energy_limits if energy_limits is not None else self.config.energy_limits
        emin, emax = elim if elim is not None else DEFAULT_ENERGY_LIMITS
        clim = color_limits if color_limits is not None else self.config.color_limits
        cmin, cmax = clim if clim is not None else DEFAULT_COLOR_LIMITS
        cmap_name = (
            colormap
            if colormap is not None
            else (self.config.colormap if self.config.colormap is not None else DEFAULT_COLORMAP)
        )
        if cmap_name not in mpl.colormaps:
            raise BandsError(
                f"Unknown matplotlib colormap {cmap_name!r}. "
                "Use a valid matplotlib colormap name (e.g. 'viridis', 'plasma', 'inferno', 'coolwarm', 'jet')."
            )

        ef, ef_known = self._effective_fermi(fermi_energy)
        out_path = savefig if savefig is not None else self.config.savefig
        wf_1b = wf_indices_1based if wf_indices_1based is not None else self.config.wf_indices_1based

        y_bands = res.shifted_energies(ef)
        weights = res.weights
        num_bands = y_bands.shape[1]

        seg_arrays: list[np.ndarray] = []
        weight_arrays: list[np.ndarray] = []
        for seg_slice in res.segment_slices:
            x = res.k_dist[seg_slice]
            if x.size < 2:
                continue
            y = y_bands[seg_slice, :]
            w = weights[seg_slice, :]

            x0 = np.broadcast_to(x[:-1, np.newaxis], (x.size - 1, num_bands))
            x1 = np.broadcast_to(x[1:, np.newaxis], (x.size - 1, num_bands))
            p0 = np.stack([x0, y[:-1, :]], axis=-1)
            p1 = np.stack([x1, y[1:, :]], axis=-1)
            segs = np.stack([p0, p1], axis=-2).reshape(-1, 2, 2)
            w_mid = (0.5 * (w[:-1, :] + w[1:, :])).reshape(-1)

            seg_arrays.append(segs)
            weight_arrays.append(w_mid)

        all_segs = np.concatenate(seg_arrays, axis=0)
        all_weights = np.concatenate(weight_arrays, axis=0)

        order = np.argsort(all_weights, kind="mergesort")
        lc = LineCollection(
            all_segs[order],
            cmap=mpl.colormaps[cmap_name],
            norm=Normalize(vmin=cmin, vmax=cmax, clip=True),
            linewidths=1.4,
        )
        lc.set_array(all_weights[order])

        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        ax.add_collection(lc)
        self._decorate_axes(ax, emin=emin, emax=emax, fermi_known=ef_known)

        cbar = fig.colorbar(lc, ax=ax, pad=0.02)
        if wf_1b is not None:
            wf_str = ",".join(str(i) for i in wf_1b)
            if len(wf_str) > 24:
                wf_str = f"{len(wf_1b)} WFs"
            cbar.set_label(f"Wannier weight (WF: {wf_str})")
        else:
            cbar.set_label("Wannier projection weight")

        fig.tight_layout()
        self.logger.info(
            "Prepared weightedPlot (elim=(%.2f, %.2f) eV, E_F=%.4f eV [known=%s], "
            "cmap=%s, clim=(%.3f, %.3f), max_weight=%.4f).",
            emin,
            emax,
            ef,
            ef_known,
            cmap_name,
            cmin,
            cmax,
            float(np.max(weights)) if weights.size else 0.0,
        )

        self._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax


class BandsWorkflow:
    """Stateful band-structure workflow separating setup, diagonalization, and plotting.

    Example::

        wf = BandsWorkflow(config)
        wf.run(kpath="G-Z-D-B-G", num_ticks=50)
        wf.plot()                             # plain bands (simplePlot)
        wf.plot(wf="1-6", cmap="plasma")      # reuses eigenvectors, no re-diag!
        wf.plot(wf="7-12", elim=(-2, 2))      # reuses eigenvectors again!
    """

    def __init__(
        self,
        config: BandPlotConfig,
        *,
        hr: HRData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.validate(require_kpath=False)
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)
        self.hr: HRData | None = hr
        self.resolved_kpath: ResolvedKPath | None = None
        self.result: BandStructureResult | None = None

        if self.config.band_dat_path is not None:
            read_band_dat(self.config.band_dat_path)

        if self.hr is None:
            assert self.config.hr_path is not None
            spinors = (
                self.config.spin_metadata.spinors
                if self.config.spin_metadata is not None
                else False
            )
            spin_order = (
                self.config.spin_metadata.spin_order
                if self.config.spin_metadata is not None
                else None
            )
            self.hr = read_hr_dat(
                self.config.hr_path,
                divide_by_degeneracy=self.config.divide_by_degeneracy,
                spinors=spinors,
                spin_order=spin_order,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )

        if (
            self.config.wout is not None
            and self.config.wout.num_wann is not None
            and self.config.wout.num_wann != self.hr.num_wann
        ):
            raise BandsError(
                f"Mismatch between .wout num_wann ({self.config.wout.num_wann}) and "
                f"_hr.dat num_wann ({self.hr.num_wann})."
            )

    def run(
        self,
        *,
        kpath: str | Sequence[str] | None = None,
        num_ticks: int | None = None,
        keep_eigenvectors: bool = True,
    ) -> BandStructureResult:
        """Resolve the k-path and diagonalize :math:`H(\\mathbf{k})` (populates ``self.result``).

        Optional ``kpath`` and ``num_ticks`` arguments update the calculation
        parameters on ``self.config`` before running and replace any previous
        ``self.result``.
        """
        if kpath is not None:
            self.config.kpath_raw = kpath if isinstance(kpath, str) else " ".join(kpath)
        if num_ticks is not None:
            self.config.num_ticks = int(num_ticks)
        
        self.config.validate(require_kpath=True)

        assert self.config.kpath_segments is not None
        if self.config.wout is None:
            raise BandsError(
                "A parsed .wout file (crystal lattice and atoms) is required to "
                "resolve high-symmetry k-points with seekpath; provide --wout or "
                "run inside a directory containing a .wout file."
            )

        self.resolved_kpath = resolve_kpath_with_seekpath(
            self.config.wout,
            self.config.kpath_segments,
            verbosity=self.config.verbosity,
            logger=self.logger,
        )

        assert self.hr is not None
        calculator = BandStructureCalculator(
            self.hr,
            self.config,
            wout=self.config.wout,
            resolved_kpath=self.resolved_kpath,
            logger=self.logger,
        )
        self.result = calculator.run(keep_eigenvectors=keep_eigenvectors)
        return self.result

    def plot(
        self,
        *,
        wf: str | Sequence[str | int] | None = _UNSET,
        energy_limits: tuple[float, float] | None = None,
        fermi_energy: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        savefig: str | Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Plot bands from ``self.result`` without re-diagonalizing or mutating raw data.

        Pass ``wf="1-6"`` to render a new Wannier-weighted projection from stored
        eigenvectors, or ``wf=None`` to explicitly force ``simplePlot`` even when
        ``self.config.wf_raw`` was set.
        """
        if self.result is None:
            raise BandsError("BandsWorkflow.run() must be called before plot().")

        if energy_limits is not None and energy_limits[0] >= energy_limits[1]:
            raise BandsError(
                f"Invalid energy limits {energy_limits} eV: EMIN must be strictly less than EMAX."
            )
        if color_limits is not None and color_limits[0] >= color_limits[1]:
            raise BandsError(
                f"Invalid color limits {color_limits}: CMIN must be strictly less than CMAX."
            )

        wf_1based: tuple[int, ...] | None
        if wf is _UNSET:
            wf_1based = self.config.wf_indices_1based
        elif wf is None:
            wf_1based = None
        else:
            wf_1based = parse_wf_indices(wf)

        if wf_1based is not None:
            assert self.hr is not None
            if wf_1based[-1] > self.hr.num_wann:
                raise BandsError(
                    f"Wannier function index {wf_1based[-1]} exceeds num_wann={self.hr.num_wann} "
                    f"(valid 1-based range: 1..{self.hr.num_wann})."
                )
            wf_0based = tuple(i - 1 for i in wf_1based)

            # Reuse cached weights if identical; otherwise derive from stored eigenvectors.
            if (
                self.result.weights is None
                or self.result.wf_indices_0based != wf_0based
            ):
                if self.result.eigenvectors is None:
                    raise BandsError(
                        "Eigenvectors were not kept during BandsWorkflow.run(); "
                        "re-run with keep_eigenvectors=True to compute new --wf projections "
                        "without re-diagonalizing."
                    )
                if self.config.verbosity >= 0:
                    print(
                        f"Wannier functions (1-based -> 0-based Python): "
                        f"{list(wf_1based)} -> {list(wf_0based)}"
                    )
                self.result.weights = compute_weights_from_eigenvectors(
                    self.result.eigenvectors, wf_0based
                )
                self.result.wf_indices_0based = wf_0based

        plotter = BandStructurePlotter(
            self.result,
            self.config,
            wout=self.config.wout,
            resolved_kpath=self.resolved_kpath,
            logger=self.logger,
        )
        out_path = Path(savefig) if savefig is not None else None

        if wf_1based is not None:
            return plotter.weightedPlot(
                energy_limits=energy_limits,
                fermi_energy=fermi_energy,
                colormap=colormap,
                color_limits=color_limits,
                wf_indices_1based=wf_1based,
                savefig=out_path,
                show=show,
                block=block,
            )
        return plotter.simplePlot(
            energy_limits=energy_limits,
            fermi_energy=fermi_energy,
            savefig=out_path,
            show=show,
            block=block,
        )


def run_bands_workflow(
    config: BandPlotConfig,
    *,
    keep_eigenvectors: bool = True,
    show: bool = True,
    block: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[BandStructureResult, Figure, Axes]:
    """Convenience wrapper executing :class:`BandsWorkflow` ``run()`` + ``plot()``."""
    workflow = BandsWorkflow(config, logger=logger)
    result = workflow.run(keep_eigenvectors=keep_eigenvectors)
    fig, ax = workflow.plot(show=show, block=block)
    return result, fig, ax
