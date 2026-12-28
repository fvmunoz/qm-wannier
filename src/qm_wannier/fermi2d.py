"""2D Fermi-surface cross-section calculation and plotting for ``qm-wannier``.

Provides :class:`Fermi2DWorkflow` with a clean three-stage lifecycle designed
for both CLI and Python library usage without repeating diagonalizations:

1. ``wf = Fermi2DWorkflow(config)`` — validates configuration and loads
   ``seedname_hr.dat`` once.
2. ``result = wf.run(fixed_axis=..., fixed_value=..., bz=..., grid=..., keep_eigenvectors=False)`` —
   builds the 2D planar k-mesh (rectangular fractional or exact 1st Brillouin
   zone slice), logs estimated RAM usage (``INFO``, elevated to ``WARNING``
   above 10 GiB), and computes raw unshifted eigenvalues (plus eigenvectors
   when ``keep_eigenvectors=True``).
3. ``fig, ax = wf.plot(wf=..., fermi_velocity=..., fermi_energy=..., cmap=..., clim=...)`` —
   reuses ``result`` without mutating raw ``energies``, ``k_frac_grid``,
   ``eigenvectors``, or ``fermi_energy``, computing and caching derived
   quantities (``result.weights``, ``result.fermi_velocity``) as needed.

Units:
    - Energies (``energies``, ``fermi_energy``): **eV**
    - Energy gradient magnitude :math:`|\\nabla_{\\mathbf{k}} E|`: **eV·Å**
    - Non-BZ coordinates: fractional reciprocal-lattice coordinates
    - BZ coordinates: Cartesian **Å^-1** (Wannier90 :math:`2\\pi` convention)
    - Wannier projection weights: dimensionless in :math:`[0, 1]`
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from qm_wannier.bands import (
    DEFAULT_COLOR_LIMITS,
    DEFAULT_COLORMAP,
    BandsError,
    compute_weights_from_eigenvectors,
    log_result_memory_estimate,
    parse_wf_indices,
    solve_hr_kpoints,
)
from qm_wannier.io import HRData, SpinMetadata, WoutData, configure_logging, read_hr_dat

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

FixedAxis = Literal["kx", "ky", "kz"]

DEFAULT_FERMI2D_GRID: tuple[int, int] = (61, 61)
"""Default 2D k-mesh resolution ``(nx, ny)`` for ``fermi2D``."""

_AXIS_INDEX: dict[FixedAxis, int] = {"kx": 0, "ky": 1, "kz": 2}
_FREE_AXES: dict[FixedAxis, tuple[tuple[int, str], tuple[int, str]]] = {
    "kx": ((1, "k_y"), (2, "k_z")),
    "ky": ((0, "k_x"), (2, "k_z")),
    "kz": ((0, "k_x"), (1, "k_y")),
}

_UNSET: Any = object()


class Fermi2DError(Exception):
    """Raised on invalid ``fermi2D`` configuration, geometry, or workflow inputs."""


@dataclass
class Fermi2DConfig:
    """Validated configuration for the ``fermi2D`` calculation and plotting workflow."""

    wout: WoutData | None = None
    spin_metadata: SpinMetadata | None = None
    hr_path: Path | None = None
    fixed_axis: FixedAxis = "kz"
    fixed_value: float = 0.0
    gamma_centered: bool = False
    bz: bool = False
    grid: tuple[int, int] = DEFAULT_FERMI2D_GRID
    fermi_energy: float | None = None
    wf_raw: str | Sequence[str | int] | None = None
    wf_indices_1based: tuple[int, ...] | None = field(default=None, init=False)
    fermi_velocity: bool = False
    colormap: str | None = None
    color_limits: tuple[float, float] | None = None
    savefig: Path | None = None
    divide_by_degeneracy: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        self.validate()

    @property
    def wf_indices_0based(self) -> tuple[int, ...] | None:
        """Return 0-based Python Wannier indices corresponding to ``wf_indices_1based``."""
        if self.wf_indices_1based is None:
            return None
        return tuple(idx - 1 for idx in self.wf_indices_1based)

    def validate(self) -> None:
        """Validate plane selection, grid, Wannier indices, and color limits."""
        if self.hr_path is None:
            raise Fermi2DError("A Wannier90 _hr.dat file (--hr) must be provided for fermi2D.")

        if self.fixed_axis not in _AXIS_INDEX:
            raise Fermi2DError(
                f"Invalid fixed_axis {self.fixed_axis!r}; expected one of 'kx', 'ky', 'kz'."
            )

        nx, ny = self.grid
        if nx < 3 or ny < 3:
            raise Fermi2DError(
                f"Invalid 2D grid ({nx}, {ny}): both dimensions must be >= 3."
            )

        if self.wf_raw is not None:
            try:
                self.wf_indices_1based = parse_wf_indices(self.wf_raw)
            except BandsError as exc:
                raise Fermi2DError(str(exc)) from exc
        else:
            self.wf_indices_1based = None

        if self.fermi_velocity and self.wf_indices_1based is not None:
            raise Fermi2DError(
                "Options --velocity/--fermi-velocity and --wf are mutually exclusive; "
                "provide at most one."
            )

        if self.color_limits is not None:
            cmin, cmax = self.color_limits
            if cmin >= cmax:
                raise Fermi2DError(
                    f"Invalid color limits ({cmin}, {cmax}): CMIN must be strictly less than CMAX."
                )


@dataclass
class Fermi2DResult:
    """Calculated 2D Fermi-surface data on a planar reciprocal-space mesh.

    Primary calculation attributes (``x_grid``, ``y_grid``, ``k_frac_grid``,
    ``energies``, ``eigenvectors``, ``fermi_energy``) remain unshifted and are
    not mutated by plotting calls; derived projection caches (``weights``,
    ``wf_indices_0based``, ``fermi_velocity``) may be populated or updated in
    :meth:`Fermi2DWorkflow.plot`.

    Attributes:
        x_1d: 1D x-axis coordinates, shape ``(nx,)``.
        y_1d: 1D y-axis coordinates, shape ``(ny,)``.
        x_grid: 2D x-coordinates (``indexing="xy"``), shape ``(ny, nx)``.
        y_grid: 2D y-coordinates (``indexing="xy"``), shape ``(ny, nx)``.
        k_frac_grid: Fractional reciprocal coordinates at every grid point,
            shape ``(ny, nx, 3)``.
        energies: Raw unshifted band eigenvalues in **eV**, shape ``(ny, nx, num_wann)``.
        fermi_energy: Default Fermi energy in **eV** (``0.0`` when unavailable).
        fermi_energy_known: Whether ``fermi_energy`` was resolved explicitly or
            from ``.wout`` (``False`` when defaulted to ``0.0`` eV).
        fixed_axis: Fixed fractional reciprocal axis (``"kx"``, ``"ky"``, or ``"kz"``).
        fixed_value: Fractional coordinate value along ``fixed_axis``.
        x_label: Plot x-axis label.
        y_label: Plot y-axis label.
        bz: ``True`` if computed as a Cartesian 1st Brillouin-zone slice.
        gamma_centered: Whether the plot is centered at :math:`\\Gamma`.
        bz_polygon: Ordered CCW vertices of the 2D BZ polygon in **Å^-1**,
            shape ``(M, 2)``, or ``None`` when ``bz=False``.
        eigenvectors: Optional complex eigenstates ``eigenvectors[iy, ix, i, n]``,
            shape ``(ny, nx, num_wann, num_wann)``, dtype ``complex128``.
        weights: Optional derived Wannier-projected weights, shape ``(ny, nx, num_wann)``.
        wf_indices_0based: Optional 0-based Wannier indices used for ``weights``.
        fermi_velocity: Optional cached :math:`|\\nabla_{\\mathbf{k}} E|` in **eV·Å**,
            shape ``(ny, nx, num_wann)``.
    """

    x_1d: np.ndarray
    y_1d: np.ndarray
    x_grid: np.ndarray
    y_grid: np.ndarray
    k_frac_grid: np.ndarray
    energies: np.ndarray
    fermi_energy: float
    fermi_energy_known: bool
    fixed_axis: FixedAxis
    fixed_value: float
    x_label: str
    y_label: str
    bz: bool
    gamma_centered: bool
    bz_polygon: np.ndarray | None = None
    eigenvectors: np.ndarray | None = None
    weights: np.ndarray | None = None
    wf_indices_0based: tuple[int, ...] | None = None
    fermi_velocity: np.ndarray | None = None

    @property
    def energies_relative(self) -> np.ndarray:
        """Return derived :math:`E_n(\\mathbf{k}) - E_F` in **eV**, shape ``(ny, nx, num_wann)``."""
        return self.energies - self.fermi_energy

    def shifted_energies(self, fermi_energy: float | None = None) -> np.ndarray:
        """Return a derived shifted energy array without mutating ``energies`` or ``fermi_energy``."""
        ef = self.fermi_energy if fermi_energy is None else float(fermi_energy)
        return self.energies - ef


# ---------------------------------------------------------------------------
# Pure-NumPy 2D Brillouin-zone cross-section geometry (Sutherland-Hodgman)
# ---------------------------------------------------------------------------


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    a: float,
    b: float,
    d: float,
    *,
    tol: float = 1e-11,
) -> list[tuple[float, float]]:
    """Clip a 2D convex polygon against the half-plane ``a * x + b * y <= d``."""
    if not poly:
        return []

    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s1 = a * x1 + b * y1 - d
        s2 = a * x2 + b * y2 - d
        in1 = s1 <= tol
        in2 = s2 <= tol

        if in1 and in2:
            out.append((x2, y2))
        elif in1 and not in2:
            denom = s1 - s2
            if abs(denom) > 1e-15:
                t = s1 / denom
                out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        elif not in1 and in2:
            denom = s1 - s2
            if abs(denom) > 1e-15:
                t = s1 / denom
                out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
            out.append((x2, y2))

    cleaned: list[tuple[float, float]] = []
    for pt in out:
        if not cleaned or (abs(pt[0] - cleaned[-1][0]) > 1e-9 or abs(pt[1] - cleaned[-1][1]) > 1e-9):
            cleaned.append(pt)
    if len(cleaned) > 1 and (
        abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-9
        and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-9
    ):
        cleaned.pop()
    return cleaned


def compute_bz_slice_polygon(
    lattice_vectors: np.ndarray,
    *,
    fixed_axis: FixedAxis = "kz",
    fixed_value: float = 0.0,
    n_shell: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the exact 2D polygon of the 1st Brillouin zone sliced at a fixed fractional plane."""
    cell = np.asarray(lattice_vectors, dtype=np.float64)
    if cell.shape != (3, 3):
        raise Fermi2DError(f"lattice_vectors must have shape (3, 3), got {cell.shape}.")

    recip = 2.0 * np.pi * np.linalg.inv(cell).T

    fixed_idx = _AXIS_INDEX[fixed_axis]
    (i1, _), (i2, _) = _FREE_AXES[fixed_axis]
    b1 = recip[i1]
    b2 = recip[i2]
    b_fixed = recip[fixed_idx]

    e1 = b1 / np.linalg.norm(b1)
    b2_perp = b2 - np.dot(b2, e1) * e1
    e2 = b2_perp / np.linalg.norm(b2_perp)

    k0 = fixed_value * b_fixed
    origin_cart = k0 - np.dot(k0, e1) * e1 - np.dot(k0, e2) * e2

    grid_1d = np.arange(-n_shell, n_shell + 1, dtype=np.int64)
    n1, n2, n3 = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    n_ijk = np.column_stack([n1.ravel(), n2.ravel(), n3.ravel()])
    nonzero = np.any(n_ijk != 0, axis=1)
    g_vecs = n_ijk[nonzero] @ recip

    g_sq = np.einsum("ij,ij->i", g_vecs, g_vecs)
    order = np.argsort(g_sq)
    g_vecs = g_vecs[order]
    g_sq = g_sq[order]

    radius = 4.0 * float(np.max(np.linalg.norm(recip, axis=1)))
    poly: list[tuple[float, float]] = [
        (-radius, -radius),
        (radius, -radius),
        (radius, radius),
        (-radius, radius),
    ]

    for g, g2 in zip(g_vecs, g_sq):
        a = float(np.dot(g, e1))
        b = float(np.dot(g, e2))
        d = 0.5 * float(g2) - float(np.dot(origin_cart, g))
        norm_ab = float(np.hypot(a, b))
        if norm_ab < 1e-12:
            if d < -1e-9:
                raise Fermi2DError(
                    f"The slice {fixed_axis}={fixed_value} lies outside the 1st Brillouin zone "
                    "(use a fractional value within the 1st BZ, e.g. in [-0.5, 0.5])."
                )
            continue
        poly = _clip_polygon_halfplane(poly, a / norm_ab, b / norm_ab, d / norm_ab)
        if len(poly) < 3:
            raise Fermi2DError(
                f"The slice {fixed_axis}={fixed_value} does not intersect the interior "
                "of the 1st Brillouin zone."
            )

    polygon_2d = np.asarray(poly, dtype=np.float64)
    return polygon_2d, origin_cart, e1, e2


def _bilinear_interp_2d(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    z_grid: np.ndarray,
    qx: np.ndarray,
    qy: np.ndarray,
) -> np.ndarray:
    """Fast vectorized bilinear interpolation on a uniform 2D grid ``z_grid[ny, nx]``."""
    nx = x_1d.size
    ny = y_1d.size
    dx = (x_1d[-1] - x_1d[0]) / (nx - 1)
    dy = (y_1d[-1] - y_1d[0]) / (ny - 1)

    fx = np.clip((qx - x_1d[0]) / dx, 0.0, nx - 1.0 - 1e-12)
    fy = np.clip((qy - y_1d[0]) / dy, 0.0, ny - 1.0 - 1e-12)

    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    tx = fx - ix
    ty = fy - iy

    ix1 = np.minimum(ix + 1, nx - 1)
    iy1 = np.minimum(iy + 1, ny - 1)

    z00 = z_grid[iy, ix]
    z10 = z_grid[iy, ix1]
    z01 = z_grid[iy1, ix]
    z11 = z_grid[iy1, ix1]

    return (
        (1.0 - tx) * (1.0 - ty) * z00
        + tx * (1.0 - ty) * z10
        + (1.0 - tx) * ty * z01
        + tx * ty * z11
    )


def _extract_lattice_vectors(wout: WoutData | None) -> np.ndarray:
    """Extract direct lattice vectors (Å) from ``wout``, raising ``Fermi2DError`` if missing."""
    if wout is None or (wout.lattice_vectors is None and wout.reciprocal_vectors is None):
        raise Fermi2DError(
            "Real-space lattice vectors from .wout are required to compute "
            "|grad_k E| (--velocity); provide --wout or run inside a directory "
            "containing a .wout file."
        )
    if wout.lattice_vectors is not None:
        return np.asarray(wout.lattice_vectors, dtype=np.float64)
    assert wout.reciprocal_vectors is not None
    return 2.0 * np.pi * np.linalg.inv(wout.reciprocal_vectors).T


def compute_velocity_from_eigenvectors(
    hr: HRData,
    k_frac: np.ndarray,
    eigenvectors: np.ndarray,
    lattice_vectors: np.ndarray,
    *,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Compute :math:`|\\nabla_{\\mathbf{k}} E|` (eV·Å) from stored eigenvectors without re-diagonalizing.

    Accepts either flat ``k_frac`` ``(N_k, 3)`` + ``eigenvectors`` ``(N_k, N_W, N_W)``
    or 2D grid ``k_frac`` ``(ny, nx, 3)`` + ``eigenvectors`` ``(ny, nx, N_W, N_W)``,
    returning ``grad_mag`` with matching leading k-dimensions ``(..., N_W)``.
    """
    k_arr = np.asarray(k_frac, dtype=np.float64)
    lead_shape = k_arr.shape[:-1]
    if k_arr.ndim < 2 or k_arr.shape[-1] != 3:
        raise Fermi2DError(f"k_frac must have trailing shape (..., 3), got {k_arr.shape}.")

    cell = np.asarray(lattice_vectors, dtype=np.float64)
    if cell.shape != (3, 3):
        raise Fermi2DError(f"lattice_vectors must have shape (3, 3), got {cell.shape}.")

    nw = hr.num_wann
    expected_evec_shape = (*lead_shape, nw, nw)
    if eigenvectors.shape != expected_evec_shape:
        raise Fermi2DError(
            f"eigenvectors shape {eigenvectors.shape} does not match expected {expected_evec_shape}."
        )

    k_flat = k_arr.reshape(-1, 3)
    evecs_flat = eigenvectors.reshape(-1, nw, nw)
    n_k = k_flat.shape[0]
    if n_k == 0:
        return np.empty((*lead_shape, nw), dtype=np.float64)

    h_r_flat = np.ascontiguousarray(
        hr.weighted_hoppings.reshape(hr.nrpts, nw * nw),
        dtype=np.complex128,
    )
    r_vecs_t = np.ascontiguousarray(hr.r_vectors.T, dtype=np.float64)
    r_cart = hr.r_vectors.astype(np.float64) @ cell
    dh_r_flat = [
        np.ascontiguousarray(
            ((1j * r_cart[:, alpha])[:, np.newaxis] * h_r_flat),
            dtype=np.complex128,
        )
        for alpha in range(3)
    ]

    target_bytes = 64 * 1024 * 1024
    if chunk_size is None:
        bytes_per_k = max(1, (nw * nw + hr.nrpts) * 48)
        chunk_size = max(1, min(n_k, target_bytes // bytes_per_k))
    elif chunk_size <= 0:
        raise Fermi2DError(f"chunk_size must be positive, got {chunk_size}.")

    grad_mag = np.empty((n_k, nw), dtype=np.float64)
    two_pi = 2.0 * np.pi

    for start in range(0, n_k, chunk_size):
        stop = min(start + chunk_size, n_k)
        k_chunk = k_flat[start:stop]
        evecs_c = evecs_flat[start:stop]
        kc = stop - start

        angles = two_pi * (k_chunk @ r_vecs_t)
        phases = np.empty(angles.shape, dtype=np.complex128)
        np.cos(angles, out=phases.real)
        np.sin(angles, out=phases.imag)

        grad_sq = np.zeros((kc, nw), dtype=np.float64)
        for alpha in range(3):
            dh_k = (phases @ dh_r_flat[alpha]).reshape(kc, nw, nw)
            dh_k = 0.5 * (dh_k + dh_k.conj().swapaxes(-1, -2))
            tmp = dh_k @ evecs_c
            v_alpha = np.sum(
                evecs_c.real * tmp.real + evecs_c.imag * tmp.imag,
                axis=1,
            )
            grad_sq += v_alpha * v_alpha

        grad_mag[start:stop] = np.sqrt(grad_sq)

    return grad_mag.reshape(*lead_shape, nw)


def solve_hr_bands_and_velocity(
    hr: HRData,
    k_frac: np.ndarray,
    lattice_vectors: np.ndarray,
    *,
    keep_eigenvectors: bool = False,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute eigenvalues (eV), exact :math:`|\\nabla_{\\mathbf{k}} E|` (eV·Å), and optional eigenvectors."""
    k_arr = np.asarray(k_frac, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise Fermi2DError(f"k_frac must have shape (N_k, 3), got {k_arr.shape}.")

    cell = np.asarray(lattice_vectors, dtype=np.float64)
    if cell.shape != (3, 3):
        raise Fermi2DError(f"lattice_vectors must have shape (3, 3), got {cell.shape}.")

    n_k = k_arr.shape[0]
    nw = hr.num_wann
    if n_k == 0:
        empty = np.empty((0, nw), dtype=np.float64)
        empty_v = np.empty((0, nw, nw), dtype=np.complex128) if keep_eigenvectors else None
        return empty, empty.copy(), empty_v

    h_r_flat = np.ascontiguousarray(
        hr.weighted_hoppings.reshape(hr.nrpts, nw * nw),
        dtype=np.complex128,
    )
    r_vecs_t = np.ascontiguousarray(hr.r_vectors.T, dtype=np.float64)
    r_cart = hr.r_vectors.astype(np.float64) @ cell
    dh_r_flat = [
        np.ascontiguousarray(
            ((1j * r_cart[:, alpha])[:, np.newaxis] * h_r_flat),
            dtype=np.complex128,
        )
        for alpha in range(3)
    ]

    target_bytes = 64 * 1024 * 1024
    if chunk_size is None:
        bytes_per_k = max(1, (nw * nw + hr.nrpts) * 48)
        chunk_size = max(1, min(n_k, target_bytes // bytes_per_k))
    elif chunk_size <= 0:
        raise Fermi2DError(f"chunk_size must be positive, got {chunk_size}.")

    eigenvalues = np.empty((n_k, nw), dtype=np.float64)
    grad_mag = np.empty((n_k, nw), dtype=np.float64)
    eigenvectors = (
        np.empty((n_k, nw, nw), dtype=np.complex128) if keep_eigenvectors else None
    )
    two_pi = 2.0 * np.pi

    for start in range(0, n_k, chunk_size):
        stop = min(start + chunk_size, n_k)
        k_chunk = k_arr[start:stop]
        kc = stop - start

        angles = two_pi * (k_chunk @ r_vecs_t)
        phases = np.empty(angles.shape, dtype=np.complex128)
        np.cos(angles, out=phases.real)
        np.sin(angles, out=phases.imag)

        h_k = (phases @ h_r_flat).reshape(kc, nw, nw)
        h_k = 0.5 * (h_k + h_k.conj().swapaxes(-1, -2))
        evals_c, evecs_c = np.linalg.eigh(h_k)
        eigenvalues[start:stop] = evals_c
        if eigenvectors is not None:
            eigenvectors[start:stop] = evecs_c

        grad_sq = np.zeros((kc, nw), dtype=np.float64)
        for alpha in range(3):
            dh_k = (phases @ dh_r_flat[alpha]).reshape(kc, nw, nw)
            dh_k = 0.5 * (dh_k + dh_k.conj().swapaxes(-1, -2))
            tmp = dh_k @ evecs_c
            v_alpha = np.sum(
                evecs_c.real * tmp.real + evecs_c.imag * tmp.imag,
                axis=1,
            )
            grad_sq += v_alpha * v_alpha

        grad_mag[start:stop] = np.sqrt(grad_sq)

    return eigenvalues, grad_mag, eigenvectors


def compute_hr_bands_and_velocity(
    hr: HRData,
    k_frac: np.ndarray,
    lattice_vectors: np.ndarray,
    *,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight-binding eigenvalues (eV) and exact :math:`|\\nabla_{\\mathbf{k}} E|` (eV·Å)."""
    eigenvalues, grad_mag, _ = solve_hr_bands_and_velocity(
        hr,
        k_frac,
        lattice_vectors,
        keep_eigenvectors=False,
        chunk_size=chunk_size,
    )
    return eigenvalues, grad_mag


def _resolve_fermi2d_energy(
    config: Fermi2DConfig,
    wout: WoutData | None,
    *,
    logger: logging.Logger,
) -> tuple[float, bool]:
    """Resolve Fermi energy in **eV** for ``fermi2D`` with warning fallback."""
    if config.fermi_energy is not None:
        logger.info("Using explicit Fermi energy: %.6f eV", config.fermi_energy)
        return float(config.fermi_energy), True

    target_wout = wout if wout is not None else config.wout
    if target_wout is not None and target_wout.fermi_energy is not None:
        logger.info(
            "Using Fermi energy from .wout (%s): %.6f eV",
            target_wout.source,
            target_wout.fermi_energy,
        )
        return float(target_wout.fermi_energy), True

    logger.warning(
        "Fermi energy was not provided and is unavailable in .wout; "
        "defaulting to 0.0 eV. Set it explicitly via '-f <E_F_eV | .win | OUTCAR>'."
    )
    return 0.0, False


# ---------------------------------------------------------------------------
# Calculator, Plotter, and Stateful Workflow
# ---------------------------------------------------------------------------


class Fermi2DCalculator:
    """Vectorized 2D Fermi-surface calculator from ``HRData`` and ``WoutData``."""

    def __init__(
        self,
        hr: HRData,
        config: Fermi2DConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.hr = hr
        self.wout = wout if wout is not None else config.wout
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)

    def run(self, *, keep_eigenvectors: bool = False) -> Fermi2DResult:
        """Build the 2D planar k-mesh and compute eigenvalues (and optional eigenvectors/weights/velocity)."""
        wf_1based = self.config.wf_indices_1based
        wf_0based = self.config.wf_indices_0based
        if wf_1based is not None:
            assert wf_0based is not None
            if wf_1based[-1] > self.hr.num_wann:
                raise Fermi2DError(
                    f"Wannier function index {wf_1based[-1]} exceeds num_wann={self.hr.num_wann} "
                    f"(valid 1-based range: 1..{self.hr.num_wann})."
                )
            if self.config.verbosity >= 0:
                print(
                    f"Wannier functions (1-based -> 0-based Python): "
                    f"{list(wf_1based)} -> {list(wf_0based)}"
                )

        nx, ny = self.config.grid
        fixed_axis = self.config.fixed_axis
        fixed_value = self.config.fixed_value
        fixed_idx = _AXIS_INDEX[fixed_axis]
        (i1, name1), (i2, name2) = _FREE_AXES[fixed_axis]

        t0 = time.perf_counter()
        bz_polygon: np.ndarray | None = None

        if self.config.bz:
            if self.wout is None or self.wout.lattice_vectors is None:
                raise Fermi2DError(
                    "A parsed .wout file with lattice vectors is required for --bz; "
                    "provide --wout or run inside a directory containing a .wout file."
                )
            cell = np.asarray(self.wout.lattice_vectors, dtype=np.float64)
            bz_polygon, origin_cart, e1, e2 = compute_bz_slice_polygon(
                cell,
                fixed_axis=fixed_axis,
                fixed_value=fixed_value,
            )
            self.logger.info(
                "Computed 1st BZ slice polygon (%d vertices) at %s=%.4f.",
                bz_polygon.shape[0],
                fixed_axis,
                fixed_value,
            )

            xmin, ymin = bz_polygon.min(axis=0)
            xmax, ymax = bz_polygon.max(axis=0)
            pad_x = (xmax - xmin) / max(1, nx - 2)
            pad_y = (ymax - ymin) / max(1, ny - 2)
            x_1d = np.linspace(xmin - pad_x, xmax + pad_x, nx, dtype=np.float64)
            y_1d = np.linspace(ymin - pad_y, ymax + pad_y, ny, dtype=np.float64)
            x_grid, y_grid = np.meshgrid(x_1d, y_1d, indexing="xy")

            k_cart = (
                origin_cart[np.newaxis, np.newaxis, :]
                + x_grid[:, :, np.newaxis] * e1[np.newaxis, np.newaxis, :]
                + y_grid[:, :, np.newaxis] * e2[np.newaxis, np.newaxis, :]
            )
            k_frac_grid = (k_cart @ cell.T) / (2.0 * np.pi)
            x_label = rf"${name1}$ ($\mathrm{{\AA}}^{{-1}}$)"
            y_label = rf"${name2}$ ($\mathrm{{\AA}}^{{-1}}$)"
            gamma_centered = True
        else:
            lo, hi = (-0.5, 0.5) if self.config.gamma_centered else (0.0, 1.0)
            x_1d = np.linspace(lo, hi, nx, dtype=np.float64)
            y_1d = np.linspace(lo, hi, ny, dtype=np.float64)
            x_grid, y_grid = np.meshgrid(x_1d, y_1d, indexing="xy")

            k_frac_grid = np.empty((ny, nx, 3), dtype=np.float64)
            k_frac_grid[:, :, fixed_idx] = fixed_value
            k_frac_grid[:, :, i1] = x_grid
            k_frac_grid[:, :, i2] = y_grid

            x_label = rf"${name1}$ (frac.)"
            y_label = rf"${name2}$ (frac.)"
            gamma_centered = self.config.gamma_centered

        log_result_memory_estimate(
            "fermi2D",
            n_k=nx * ny,
            num_wann=self.hr.num_wann,
            keep_eigenvectors=keep_eigenvectors,
            has_weights=(wf_0based is not None),
            has_velocity=self.config.fermi_velocity,
            logger=self.logger,
        )

        k_flat = k_frac_grid.reshape(-1, 3)
        weights_flat: np.ndarray | None = None
        velocity_flat: np.ndarray | None = None
        evecs_flat: np.ndarray | None = None

        if self.config.fermi_velocity:
            vel_cell = _extract_lattice_vectors(self.wout)
            energies_flat, velocity_flat, evecs_flat = solve_hr_bands_and_velocity(
                self.hr,
                k_flat,
                vel_cell,
                keep_eigenvectors=keep_eigenvectors,
            )
        else:
            energies_flat, weights_flat, evecs_flat = solve_hr_kpoints(
                self.hr,
                k_flat,
                wf_indices_0based=wf_0based,
                keep_eigenvectors=keep_eigenvectors,
            )

        energies = energies_flat.reshape(ny, nx, self.hr.num_wann)
        eigenvectors = (
            evecs_flat.reshape(ny, nx, self.hr.num_wann, self.hr.num_wann)
            if evecs_flat is not None
            else None
        )
        weights = (
            weights_flat.reshape(ny, nx, self.hr.num_wann)
            if weights_flat is not None
            else None
        )
        fermi_velocity = (
            velocity_flat.reshape(ny, nx, self.hr.num_wann)
            if velocity_flat is not None
            else None
        )

        fermi_energy, fermi_known = _resolve_fermi2d_energy(
            self.config,
            self.wout,
            logger=self.logger,
        )

        e_rel = energies - fermi_energy
        crossing = [
            b
            for b in range(self.hr.num_wann)
            if float(np.min(e_rel[:, :, b])) <= 0.0 <= float(np.max(e_rel[:, :, b]))
        ]
        elapsed = time.perf_counter() - t0
        self.logger.info(
            "Computed fermi2D (%dx%d=%d k-points, %s=%.4f, bz=%s, gamma=%s, "
            "weighted=%s, velocity=%s, keep_eigenvectors=%s) in %.3f s: "
            "%d/%d bands cross E_F=%.4f eV.",
            nx,
            ny,
            nx * ny,
            fixed_axis,
            fixed_value,
            self.config.bz,
            gamma_centered,
            weights is not None,
            fermi_velocity is not None,
            keep_eigenvectors,
            elapsed,
            len(crossing),
            self.hr.num_wann,
            fermi_energy,
        )
        if not crossing:
            self.logger.warning(
                "No bands cross E_F=%.4f eV on the %s=%.4f plane "
                "(plane energy range: [%.4f, %.4f] eV).",
                fermi_energy,
                fixed_axis,
                fixed_value,
                float(np.min(energies)),
                float(np.max(energies)),
            )

        return Fermi2DResult(
            x_1d=x_1d,
            y_1d=y_1d,
            x_grid=x_grid,
            y_grid=y_grid,
            k_frac_grid=k_frac_grid,
            energies=energies,
            fermi_energy=fermi_energy,
            fermi_energy_known=fermi_known,
            fixed_axis=fixed_axis,
            fixed_value=fixed_value,
            x_label=x_label,
            y_label=y_label,
            bz=self.config.bz,
            gamma_centered=gamma_centered,
            bz_polygon=bz_polygon,
            eigenvectors=eigenvectors,
            weights=weights,
            wf_indices_0based=wf_0based,
            fermi_velocity=fermi_velocity,
        )


class Fermi2DPlotter:
    """Matplotlib 2D Fermi-surface plotter supporting ``simplePlot``, ``weightedPlot``, and ``velocityPlot``.

    Never mutates ``result.energies``, ``result.k_frac_grid``,
    ``result.eigenvectors``, or ``result.fermi_energy``; energy shifts are
    computed as derived arrays.
    """

    def __init__(
        self,
        result: Fermi2DResult,
        config: Fermi2DConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.result = result
        self.config = config
        self.wout = wout if wout is not None else config.wout
        self.logger = configure_logging(config.verbosity, logger=logger)

    def _effective_fermi(self, fermi_energy: float | None) -> float:
        """Resolve plot-time Fermi energy without mutating ``self.result``."""
        return self.result.fermi_energy if fermi_energy is None else float(fermi_energy)

    def _log_lattice_orthogonality(self, *, ortho_tol: float = 1e-4) -> None:
        """Log real and reciprocal lattices and check orthogonality of the constant vector.

        Logs at ``INFO`` if the held-constant reciprocal vector is orthogonal to
        the two in-plane reciprocal vectors, or at ``WARNING`` if non-orthogonal.
        """
        res = self.result
        if self.wout is None or (
            self.wout.lattice_vectors is None and self.wout.reciprocal_vectors is None
        ):
            self.logger.warning(
                "Real and reciprocal lattice vectors are unavailable (no .wout); "
                "cannot check orthogonality of constant axis %s.",
                res.fixed_axis,
            )
            return

        if self.wout.lattice_vectors is not None:
            real_lat = np.asarray(self.wout.lattice_vectors, dtype=np.float64)
        else:
            assert self.wout.reciprocal_vectors is not None
            real_lat = 2.0 * np.pi * np.linalg.inv(self.wout.reciprocal_vectors).T

        if self.wout.reciprocal_vectors is not None:
            recip_lat = np.asarray(self.wout.reciprocal_vectors, dtype=np.float64)
        else:
            recip_lat = 2.0 * np.pi * np.linalg.inv(real_lat).T

        fixed_idx = _AXIS_INDEX[res.fixed_axis]
        (i1, _), (i2, _) = _FREE_AXES[res.fixed_axis]
        b_fixed = recip_lat[fixed_idx]
        b_o1 = recip_lat[i1]
        b_o2 = recip_lat[i2]

        cos1 = float(
            np.clip(
                np.dot(b_fixed, b_o1) / (np.linalg.norm(b_fixed) * np.linalg.norm(b_o1)),
                -1.0,
                1.0,
            )
        )
        cos2 = float(
            np.clip(
                np.dot(b_fixed, b_o2) / (np.linalg.norm(b_fixed) * np.linalg.norm(b_o2)),
                -1.0,
                1.0,
            )
        )
        ang1 = float(np.degrees(np.arccos(cos1)))
        ang2 = float(np.degrees(np.arccos(cos2)))
        is_orthogonal = (abs(cos1) <= ortho_tol) and (abs(cos2) <= ortho_tol)
        level = logging.INFO if is_orthogonal else logging.WARNING

        self.logger.log(
            level,
            "Real lattice vectors (Ang):\n"
            "  a_1 = (%10.5f, %10.5f, %10.5f)\n"
            "  a_2 = (%10.5f, %10.5f, %10.5f)\n"
            "  a_3 = (%10.5f, %10.5f, %10.5f)",
            *real_lat[0],
            *real_lat[1],
            *real_lat[2],
        )
        self.logger.log(
            level,
            "Reciprocal lattice vectors (Ang^-1):\n"
            "  b_1 = (%10.5f, %10.5f, %10.5f)\n"
            "  b_2 = (%10.5f, %10.5f, %10.5f)\n"
            "  b_3 = (%10.5f, %10.5f, %10.5f)",
            *recip_lat[0],
            *recip_lat[1],
            *recip_lat[2],
        )
        if is_orthogonal:
            self.logger.log(
                level,
                "Constant reciprocal vector b_%d (%s=%.4f) is orthogonal to "
                "b_%d (%.2f deg) and b_%d (%.2f deg).",
                fixed_idx + 1,
                res.fixed_axis,
                res.fixed_value,
                i1 + 1,
                ang1,
                i2 + 1,
                ang2,
            )
        else:
            self.logger.log(
                level,
                "Constant reciprocal vector b_%d (%s=%.4f) is NON-orthogonal to "
                "the in-plane vectors: angle(b_%d, b_%d)=%.2f deg, angle(b_%d, b_%d)=%.2f deg.",
                fixed_idx + 1,
                res.fixed_axis,
                res.fixed_value,
                fixed_idx + 1,
                i1 + 1,
                ang1,
                fixed_idx + 1,
                i2 + 1,
                ang2,
            )

    def _setup_axes(self, ax: Axes, *, fermi_energy: float):
        """Configure labels, limits, aspect ratio, and optional BZ polygon patch."""
        from matplotlib.patches import Polygon

        self._log_lattice_orthogonality()
        res = self.result
        bz_patch = None

        if res.bz and res.bz_polygon is not None:
            bz_patch = Polygon(
                res.bz_polygon,
                closed=True,
                facecolor="none",
                edgecolor="black",
                linewidth=1.4,
                zorder=5,
            )
            ax.add_patch(bz_patch)
            xmin, ymin = res.bz_polygon.min(axis=0)
            xmax, ymax = res.bz_polygon.max(axis=0)
            mx = 0.08 * (xmax - xmin)
            my = 0.08 * (ymax - ymin)
            ax.set_xlim(float(xmin - mx), float(xmax + mx))
            ax.set_ylim(float(ymin - my), float(ymax + my))
            ax.set_aspect("equal", adjustable="box")
        else:
            lo, hi = (-0.5, 0.5) if res.gamma_centered else (0.0, 1.0)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")

        ax.axhline(0.0, color="0.80", linewidth=0.6, linestyle=":", zorder=0)
        ax.axvline(0.0, color="0.80", linewidth=0.6, linestyle=":", zorder=0)
        ax.set_xlabel(res.x_label)
        ax.set_ylabel(res.y_label)
        ax.tick_params(direction="in", top=True, right=True)

        axis_tex = res.fixed_axis[0] + "_" + res.fixed_axis[1]
        mode_tag = "1st BZ" if res.bz else (r"$\Gamma$-centered" if res.gamma_centered else "[0,1]x[0,1]")
        ax.set_title(
            rf"2D Fermi Surface (${axis_tex} = {res.fixed_value:g}$, $E_F = {fermi_energy:.4f}$ eV, {mode_tag})"
        )
        return bz_patch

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
            self.logger.info("Saved 2D Fermi-surface figure to: %s", out_path)
            plt.close(fig)
            return

        if show:
            fig.show()
            if block:
                plt.show(block=True)

    def simplePlot(
        self,
        *,
        fermi_energy: float | None = None,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render plain 2D Fermi-surface iso-contours at :math:`E = E_F`."""
        import contourpy
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        res = self.result
        ef = self._effective_fermi(fermi_energy)
        out_path = savefig if savefig is not None else self.config.savefig
        e_rel = res.shifted_energies(ef)
        num_bands = e_rel.shape[2]

        fig, ax = plt.subplots(figsize=(6.2, 6.0))
        bz_patch = self._setup_axes(ax, fermi_energy=ef)

        all_lines: list[np.ndarray] = []
        for b in range(num_bands):
            z = e_rel[:, :, b]
            if float(np.min(z)) > 0.0 or float(np.max(z)) < 0.0:
                continue
            gen = contourpy.contour_generator(x=res.x_grid, y=res.y_grid, z=z)
            for polyline in gen.lines(0.0):
                if polyline.shape[0] >= 2:
                    all_lines.append(polyline)

        if all_lines:
            lc = LineCollection(all_lines, colors="#1f4e79", linewidths=1.5, zorder=3)
            if bz_patch is not None:
                lc.set_clip_path(bz_patch)
            ax.add_collection(lc)

        fig.tight_layout()
        self.logger.info(
            "Prepared fermi2D simplePlot (%d contour polylines, bz=%s, gamma=%s, E_F=%.4f eV).",
            len(all_lines),
            res.bz,
            res.gamma_centered,
            ef,
        )
        self._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax

    def _render_colored_contours(
        self,
        scalar_field: np.ndarray,
        *,
        colorbar_label: str,
        default_clim: tuple[float, float] | None,
        plot_name: str,
        fermi_energy: float | None,
        colormap: str | None,
        color_limits: tuple[float, float] | None,
        savefig: Path | None,
        show: bool,
        block: bool,
    ) -> tuple[Figure, Axes]:
        """Shared renderer for scalar-colored Fermi contours (weights or |grad_k E|)."""
        import contourpy
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.colors import Normalize

        res = self.result
        cmap_name = (
            colormap
            if colormap is not None
            else (self.config.colormap if self.config.colormap is not None else DEFAULT_COLORMAP)
        )
        if cmap_name not in mpl.colormaps:
            raise Fermi2DError(
                f"Unknown matplotlib colormap {cmap_name!r}. "
                "Use a valid matplotlib colormap name (e.g. 'viridis', 'plasma', 'inferno', 'coolwarm', 'jet')."
            )

        ef = self._effective_fermi(fermi_energy)
        out_path = savefig if savefig is not None else self.config.savefig
        e_rel = res.shifted_energies(ef)
        num_bands = e_rel.shape[2]

        seg_list: list[np.ndarray] = []
        val_list: list[np.ndarray] = []

        for b in range(num_bands):
            z = e_rel[:, :, b]
            if float(np.min(z)) > 0.0 or float(np.max(z)) < 0.0:
                continue
            s_grid = scalar_field[:, :, b]
            gen = contourpy.contour_generator(x=res.x_grid, y=res.y_grid, z=z)
            for polyline in gen.lines(0.0):
                if polyline.shape[0] < 2:
                    continue
                segs = np.stack([polyline[:-1], polyline[1:]], axis=1)
                mid = 0.5 * (polyline[:-1] + polyline[1:])
                s_mid = _bilinear_interp_2d(res.x_1d, res.y_1d, s_grid, mid[:, 0], mid[:, 1])
                seg_list.append(segs)
                val_list.append(s_mid)

        clim = color_limits if color_limits is not None else self.config.color_limits
        if clim is not None:
            cmin, cmax = clim
        elif default_clim is not None:
            cmin, cmax = default_clim
        elif val_list:
            all_v = np.concatenate(val_list, axis=0)
            cmin = 0.0
            cmax = float(np.max(all_v)) if float(np.max(all_v)) > 0.0 else 1.0
        else:
            cmin, cmax = (0.0, 1.0)

        fig, ax = plt.subplots(figsize=(6.8, 6.0))
        bz_patch = self._setup_axes(ax, fermi_energy=ef)
        norm = Normalize(vmin=cmin, vmax=cmax, clip=True)
        cmap = mpl.colormaps[cmap_name]

        if seg_list:
            all_segs = np.concatenate(seg_list, axis=0)
            all_vals = np.concatenate(val_list, axis=0)
            order = np.argsort(all_vals, kind="mergesort")
            lc = LineCollection(
                all_segs[order],
                cmap=cmap,
                norm=norm,
                linewidths=1.7,
                zorder=3,
            )
            lc.set_array(all_vals[order])
            if bz_patch is not None:
                lc.set_clip_path(bz_patch)
            ax.add_collection(lc)
            mappable = lc
            max_val = float(np.max(all_vals))
        else:
            mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            max_val = 0.0

        cbar = fig.colorbar(mappable, ax=ax, pad=0.02)
        cbar.set_label(colorbar_label)

        fig.tight_layout()
        self.logger.info(
            "Prepared fermi2D %s (%d contour segments, bz=%s, gamma=%s, E_F=%.4f eV, "
            "cmap=%s, clim=(%.3f, %.3f), max_val=%.4f).",
            plot_name,
            sum(s.shape[0] for s in seg_list),
            res.bz,
            res.gamma_centered,
            ef,
            cmap_name,
            cmin,
            cmax,
            max_val,
        )
        self._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax

    def weightedPlot(
        self,
        *,
        fermi_energy: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        wf_indices_1based: tuple[int, ...] | None = None,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render color-weighted 2D Fermi-surface contours mapped by Wannier orbital weight."""
        if self.result.weights is None:
            raise Fermi2DError(
                "weightedPlot requires Wannier-projected weights; specify --wf."
            )

        wf_1b = wf_indices_1based if wf_indices_1based is not None else self.config.wf_indices_1based
        if wf_1b is not None:
            wf_str = ",".join(str(i) for i in wf_1b)
            if len(wf_str) > 24:
                wf_str = f"{len(wf_1b)} WFs"
            label = f"Wannier weight (WF: {wf_str})"
        else:
            label = "Wannier projection weight"

        return self._render_colored_contours(
            self.result.weights,
            colorbar_label=label,
            default_clim=DEFAULT_COLOR_LIMITS,
            plot_name="weightedPlot",
            fermi_energy=fermi_energy,
            colormap=colormap,
            color_limits=color_limits,
            savefig=savefig,
            show=show,
            block=block,
        )

    def velocityPlot(
        self,
        *,
        fermi_energy: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render 2D Fermi-surface contours colored by :math:`|\\nabla_{\\mathbf{k}} E|` (eV·Å)."""
        if self.result.fermi_velocity is None:
            raise Fermi2DError(
                "velocityPlot requires |grad_k E| data; specify --velocity/--fermi-velocity."
            )

        return self._render_colored_contours(
            self.result.fermi_velocity,
            colorbar_label=r"$|\nabla_{\mathbf{k}} E|$ (eV$\cdot\mathrm{\AA}$)",
            default_clim=None,
            plot_name="velocityPlot",
            fermi_energy=fermi_energy,
            colormap=colormap,
            color_limits=color_limits,
            savefig=savefig,
            show=show,
            block=block,
        )


class Fermi2DWorkflow:
    """Stateful 2D Fermi-surface workflow separating setup, diagonalization, and plotting.

    Example::

        wf = Fermi2DWorkflow(config)
        wf.run(fixed_axis="ky", fixed_value=0.0, bz=True, keep_eigenvectors=True)
        wf.plot()                                # plain Fermi contours
        wf.plot(wf="1-6", cmap="plasma")         # reuses eigenvectors, no re-diag!
        wf.plot(fermi_velocity=True, cmap="inferno")  # caches result.fermi_velocity!
        wf.plot(fermi_velocity=True, fermi_energy=5.9)  # instant cache hit, raw energies unshifted!
    """

    def __init__(
        self,
        config: Fermi2DConfig,
        *,
        hr: HRData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)
        self.hr: HRData | None = hr
        self.result: Fermi2DResult | None = None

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
            raise Fermi2DError(
                f"Mismatch between .wout num_wann ({self.config.wout.num_wann}) and "
                f"_hr.dat num_wann ({self.hr.num_wann})."
            )

    def run(
        self,
        *,
        fixed_axis: FixedAxis | None = None,
        fixed_value: float | None = None,
        gamma_centered: bool | None = None,
        bz: bool | None = None,
        grid: tuple[int, int] | None = None,
        keep_eigenvectors: bool = False,
    ) -> Fermi2DResult:
        """Build the 2D k-mesh and diagonalize :math:`H(\\mathbf{k})` (populates ``self.result``).

        Optional plane/mesh overrides update ``self.config`` before running and
        replace any previous ``self.result`` cleanly.
        """
        if fixed_axis is not None:
            self.config.fixed_axis = fixed_axis
        if fixed_value is not None:
            self.config.fixed_value = float(fixed_value)
        if gamma_centered is not None:
            self.config.gamma_centered = bool(gamma_centered)
        if bz is not None:
            self.config.bz = bool(bz)
        if grid is not None:
            self.config.grid = (int(grid[0]), int(grid[1]))

        self.config.validate()

        assert self.hr is not None
        calculator = Fermi2DCalculator(
            self.hr,
            self.config,
            wout=self.config.wout,
            logger=self.logger,
        )
        self.result = calculator.run(keep_eigenvectors=keep_eigenvectors)
        return self.result

    def plot(
        self,
        *,
        wf: str | Sequence[str | int] | None = _UNSET,
        fermi_velocity: bool = _UNSET,
        fermi_energy: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        savefig: str | Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Plot 2D Fermi surface from ``self.result`` without re-diagonalizing or mutating raw data.

        Derived projections (``self.result.weights`` and
        ``self.result.fermi_velocity``) are computed from
        ``self.result.eigenvectors`` and cached on ``self.result``.
        """
        if self.result is None:
            raise Fermi2DError("Fermi2DWorkflow.run() must be called before plot().")

        if color_limits is not None and color_limits[0] >= color_limits[1]:
            raise Fermi2DError(
                f"Invalid color limits {color_limits}: CMIN must be strictly less than CMAX."
            )

        # Resolve plot mode cleanly: explicit args override config defaults.
        if wf is not _UNSET and wf is not None and fermi_velocity is True:
            raise Fermi2DError(
                "Options wf and fermi_velocity=True are mutually exclusive in plot()."
            )

        if fermi_velocity is True:
            use_velocity = True
            wf_1based: tuple[int, ...] | None = None
        elif wf is not _UNSET and wf is not None:
            use_velocity = False
            try:
                wf_1based = parse_wf_indices(wf)
            except BandsError as exc:
                raise Fermi2DError(str(exc)) from exc
        elif fermi_velocity is False and wf is _UNSET:
            use_velocity = False
            wf_1based = self.config.wf_indices_1based
        elif wf is None and fermi_velocity is _UNSET:
            use_velocity = self.config.fermi_velocity
            wf_1based = None
        elif wf is None and fermi_velocity is False:
            use_velocity = False
            wf_1based = None
        else:
            use_velocity = self.config.fermi_velocity
            wf_1based = self.config.wf_indices_1based

        assert self.hr is not None
        out_path = Path(savefig) if savefig is not None else None
        plotter = Fermi2DPlotter(
            self.result,
            self.config,
            wout=self.config.wout,
            logger=self.logger,
        )

        if use_velocity:
            if self.result.fermi_velocity is None:
                if self.result.eigenvectors is None:
                    raise Fermi2DError(
                        "Eigenvectors were not kept during Fermi2DWorkflow.run(); "
                        "re-run with keep_eigenvectors=True (or set fermi_velocity=True "
                        "before run()) to compute |grad_k E| without re-diagonalizing."
                    )
                vel_cell = _extract_lattice_vectors(self.config.wout)
                self.result.fermi_velocity = compute_velocity_from_eigenvectors(
                    self.hr,
                    self.result.k_frac_grid,
                    self.result.eigenvectors,
                    vel_cell,
                )
            return plotter.velocityPlot(
                fermi_energy=fermi_energy,
                colormap=colormap,
                color_limits=color_limits,
                savefig=out_path,
                show=show,
                block=block,
            )

        if wf_1based is not None:
            if wf_1based[-1] > self.hr.num_wann:
                raise Fermi2DError(
                    f"Wannier function index {wf_1based[-1]} exceeds num_wann={self.hr.num_wann} "
                    f"(valid 1-based range: 1..{self.hr.num_wann})."
                )
            wf_0based = tuple(i - 1 for i in wf_1based)

            if (
                self.result.weights is None
                or self.result.wf_indices_0based != wf_0based
            ):
                if self.result.eigenvectors is None:
                    raise Fermi2DError(
                        "Eigenvectors were not kept during Fermi2DWorkflow.run(); "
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

            return plotter.weightedPlot(
                fermi_energy=fermi_energy,
                colormap=colormap,
                color_limits=color_limits,
                wf_indices_1based=wf_1based,
                savefig=out_path,
                show=show,
                block=block,
            )

        return plotter.simplePlot(
            fermi_energy=fermi_energy,
            savefig=out_path,
            show=show,
            block=block,
        )


def run_fermi2d_workflow(
    config: Fermi2DConfig,
    *,
    keep_eigenvectors: bool = False,
    show: bool = True,
    block: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[Fermi2DResult, Figure, Axes]:
    """Convenience wrapper executing :class:`Fermi2DWorkflow` ``run()`` + ``plot()``."""
    workflow = Fermi2DWorkflow(config, logger=logger)
    result = workflow.run(keep_eigenvectors=keep_eigenvectors)
    fig, ax = workflow.plot(show=show, block=block)
    return result, fig, ax
