"""3D Fermi-surface calculation, isosurface extraction, ``.bxsf`` export, and plotting.

Provides :class:`Fermi3DWorkflow` with a stateful three-stage lifecycle designed
for both CLI and Python library usage:

1. ``wf_f3d = Fermi3DWorkflow(config)`` — validates configuration and loads
   ``seedname_hr.dat`` once.
2. ``result = wf_f3d.run(grid=(31, 31, 31), keep_eigenvectors=False)`` —
   performs exact chunked diagonalization of :math:`H(\\mathbf{k})` on a
   uniform 3D periodic fractional mesh, logging estimated RAM usage (``INFO``,
   elevated to ``WARNING`` at :math:`\\ge 10\\;\\text{GiB}`). Raw eigenvalues
   remain unshifted and eigenvectors are not stored unless explicitly requested.
3. ``wf_f3d.export_bxsf("seed.bxsf")`` and/or
   ``fig, ax = wf_f3d.plot(wf=..., fermi_velocity=..., fermi_energy=..., elev=..., azim=...)`` —
   reuses ``result`` without re-diagonalizing or mutating raw data, extracting
   watertight triangle meshes via pure-NumPy Marching Tetrahedra (with exact
   3D 1st Brillouin-zone Wigner-Seitz clipping when ``bz=True``).

Units:
    - Energies (``energies``, ``fermi_energy``): **eV**
    - Energy gradient magnitude :math:`|\\nabla_{\\mathbf{k}} E|`: **eV·Å**
    - Non-BZ coordinates: fractional reciprocal-lattice coordinates
    - BZ coordinates & ``.bxsf`` spanning vectors: Cartesian **Å^-1**
      (Wannier90 :math:`2\\pi` convention)
    - Wannier projection weights: dimensionless in :math:`[0, 1]`
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import HalfspaceIntersection

from qm_wannier.bands import (
    DEFAULT_COLOR_LIMITS,
    DEFAULT_COLORMAP,
    BandsError,
    compute_weights_from_eigenvectors,
    log_result_memory_estimate,
    parse_wf_indices,
    resolve_fermi_energy,
    solve_hr_kpoints,
)
from qm_wannier.fermi2d import (
    Fermi2DError,
    compute_velocity_from_eigenvectors,
    solve_hr_bands_and_velocity,
)
from qm_wannier.io import HRData, SpinMetadata, WoutData, configure_logging, read_hr_dat
from qm_wannier.symmetry import Symmetry, SymmetryError

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D

DEFAULT_FERMI3D_GRID: tuple[int, int, int] = (31, 31, 31)
"""Default 3D k-mesh resolution ``(nx, ny, nz)`` for ``fermi3D``."""

DEFAULT_ELEV: float = 30.0
"""Default 3D Matplotlib elevation angle (degrees) for ``Axes3D.view_init``."""

DEFAULT_AZIM: float = -60.0
"""Default 3D Matplotlib azimuth angle (degrees) for ``Axes3D.view_init``."""

DEFAULT_SHELL_WINDOW: float | None = None
"""Default energy shell half-window (``None`` = automatic data-driven curvature-aware window)."""

DEFAULT_SHELL_FERMI_TOL: float = 1e-4
"""Default Fermi-energy consistency tolerance (in **eV**) when loading a ``.npz`` shell."""

SHELL_FORMAT_VERSION: int = 1
"""Schema version stored inside ``.npz`` refined Fermi-surface files."""

_UNSET: Any = object()

# Kuhn 6-tetrahedra decomposition of the unit cube [0, 1]^3.
# Corner index encoding: c = ix + 2*iy + 4*iz (0..7).
# Opposite cube faces share identical diagonals so adjacent voxels match conformingly.
_CUBE_CORNER_OFFSETS: np.ndarray = np.array(
    [
        [0, 0, 0],  # 0
        [1, 0, 0],  # 1
        [0, 1, 0],  # 2
        [1, 1, 0],  # 3
        [0, 0, 1],  # 4
        [1, 0, 1],  # 5
        [0, 1, 1],  # 6
        [1, 1, 1],  # 7
    ],
    dtype=np.int64,
)

_KUHN_TETS: np.ndarray = np.array(
    [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ],
    dtype=np.int64,
)


def _build_marching_tet_tables() -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[tuple[int, int]]]]:
    """Build exact edge-pair lookup tables for 1-triangle and 2-triangle tetrahedron cases.

    For 1-vs-3 splits, returns the 3 crossing edges ``[(a, b), ...]``.
    For 2-vs-2 splits with vertices ``{A, B}`` on one side and ``{C, D}`` on the
    other, returns the 4 crossing edges in cyclic quad order
    ``[(A, C), (A, D), (B, D), (B, C)]`` so splitting into ``(p0, p1, p2)`` and
    ``(p0, p2, p3)`` is always convex and non-self-intersecting.
    """
    one_tri: dict[int, list[tuple[int, int]]] = {}
    two_tri: dict[int, list[tuple[int, int]]] = {}
    for mask in range(1, 15):
        pos = [v for v in range(4) if (mask >> v) & 1]
        neg = [v for v in range(4) if not ((mask >> v) & 1)]
        if len(pos) == 1:
            a = pos[0]
            one_tri[mask] = [(a, neg[0]), (a, neg[1]), (a, neg[2])]
        elif len(neg) == 1:
            a = neg[0]
            one_tri[mask] = [(a, pos[0]), (a, pos[1]), (a, pos[2])]
        else:
            # 2 vs 2 split
            a, b = pos[0], pos[1]
            c, d = neg[0], neg[1]
            two_tri[mask] = [(a, c), (a, d), (b, d), (b, c)]
    return one_tri, two_tri


_MT_ONE_TRI, _MT_TWO_TRI = _build_marching_tet_tables()


class Fermi3DError(Exception):
    """Raised on invalid ``fermi3D`` configuration, geometry, or workflow inputs."""


def _normalize_refine_spec(
    refine: int | Sequence[int] | None,
) -> tuple[int, int, int]:
    """Normalize ``refine`` into ``(sx, sy, sz)`` where ``(0, 0, 0)`` means disabled."""
    if refine is None:
        return (0, 0, 0)
    if isinstance(refine, (int, np.integer)) and not isinstance(refine, bool):
        val = int(refine)
        if val < 0:
            raise Fermi3DError(f"Invalid --refine ({val}): must be >= 0.")
        return (val, val, val)
    vals = [int(v) for v in refine]
    if len(vals) == 1:
        val = vals[0]
        if val < 0:
            raise Fermi3DError(f"Invalid --refine ({val}): must be >= 0.")
        return (val, val, val)
    if len(vals) == 3:
        if all(v == 0 for v in vals):
            return (0, 0, 0)
        if any(v < 1 for v in vals):
            raise Fermi3DError(
                f"Invalid --refine {tuple(vals)}: either 0 (disabled) or all three factors >= 1."
            )
        return (vals[0], vals[1], vals[2])
    raise Fermi3DError(
        f"Invalid --refine {refine!r}: expected 1 integer N or 3 integers SX SY SZ."
    )


@dataclass
class Fermi3DConfig:
    """Validated configuration for the ``fermi3D`` calculation, export, and plotting workflow."""

    wout: WoutData | None = None
    spin_metadata: SpinMetadata | None = None
    hr_path: Path | None = None
    input_bxsf_path: Path | None = None
    input_fs_path: Path | None = None
    grid: tuple[int, int, int] = DEFAULT_FERMI3D_GRID
    grid_explicit: bool = False
    refine: tuple[int, int, int] | int = (0, 0, 0)
    shell_window: float | None = DEFAULT_SHELL_WINDOW
    gamma_centered: bool = False
    bz: bool = False
    fermi_energy: float | None = None
    wf_raw: str | Sequence[str | int] | None = None
    wf_indices_1based: tuple[int, ...] | None = field(default=None, init=False)
    fermi_velocity: bool = False
    colormap: str | None = None
    color_limits: tuple[float, float] | None = None
    elev: float | None = None
    azim: float | None = None
    savefig: Path | None = None
    bxsf_path: Path | None = None
    out_fs_path: Path | None = None
    all_bands: bool = False
    no_plot: bool = False
    tr_symm: bool | None = None
    use_sym: bool = True
    divide_by_degeneracy: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        self.validate()

    @property
    def refine_tuple(self) -> tuple[int, int, int]:
        """Normalized 3-tuple ``(sx, sy, sz)`` where ``(0, 0, 0)`` means disabled."""
        return _normalize_refine_spec(self.refine)

    @property
    def refine_enabled(self) -> bool:
        """Return ``True`` when sparse active-voxel refinement is enabled (``refine >= 1``)."""
        return self.refine_tuple[0] >= 1

    @property
    def wf_indices_0based(self) -> tuple[int, ...] | None:
        """Return 0-based Python Wannier indices corresponding to ``wf_indices_1based``."""
        if self.wf_indices_1based is None:
            return None
        return tuple(idx - 1 for idx in self.wf_indices_1based)

    def validate(self) -> None:
        """Validate grid dimensions, refinement, Wannier indices, color limits, and options."""
        if self.input_fs_path is not None and (
            self.hr_path is not None or self.input_bxsf_path is not None
        ):
            raise Fermi3DError(
                "Option --in-fs/--input-fs cannot be combined with --hr or --in-bxsf."
            )
        if (
            self.hr_path is None
            and self.input_bxsf_path is None
            and self.input_fs_path is None
        ):
            raise Fermi3DError(
                "One of --hr (seedname_hr.dat), --in-bxsf (.bxsf), or --in-fs (.npz) "
                "must be provided for fermi3D."
            )

        self.refine = _normalize_refine_spec(self.refine)
        if self.shell_window is not None and self.shell_window < 0.0:
            raise Fermi3DError(
                f"Invalid --shell-window ({self.shell_window} eV): must be >= 0.0."
            )

        if (
            self.input_bxsf_path is not None
            and self.hr_path is None
            and any(s > 1 for s in self.refine)
        ):
            raise Fermi3DError(
                f"--refine {self.refine} (> 1) requires a tight-binding Hamiltonian (--hr) "
                "to evaluate H(k) on fine sub-voxels; --in-bxsf without --hr only supports --refine 0 or 1."
            )
        if self.input_fs_path is not None and self.bxsf_path is not None:
            raise Fermi3DError(
                "Cannot export --bxsf when loading a sparse --in-fs (.npz) shell; "
                ".bxsf export always uses a full coarse 3D grid (--hr or --in-bxsf)."
            )
        if self.out_fs_path is not None and not self.refine_enabled and self.input_fs_path is None:
            raise Fermi3DError(
                "--out-fs requires --refine N (with N >= 1) to construct the sparse voxel shell."
            )
        if (
            self.input_bxsf_path is not None
            and (self.wf_raw is not None or self.fermi_velocity)
            and not (self.hr_path is not None and any(s > 1 for s in self.refine))
        ):
            raise Fermi3DError(
                "Options --wf and --velocity require diagonalizing --hr (either without --in-bxsf, "
                "or combined with --hr --refine N with N >= 2)."
            )

        if len(self.grid) != 3:
            raise Fermi3DError(
                f"Invalid 3D grid {self.grid!r}: expected a 3-tuple (nx, ny, nz)."
            )
        nx, ny, nz = self.grid
        if nx < 3 or ny < 3 or nz < 3:
            raise Fermi3DError(
                f"Invalid 3D grid ({nx}, {ny}, {nz}): all three dimensions must be >= 3."
            )

        if self.wf_raw is not None:
            try:
                self.wf_indices_1based = parse_wf_indices(self.wf_raw)
            except BandsError as exc:
                raise Fermi3DError(str(exc)) from exc
        else:
            self.wf_indices_1based = None

        if self.fermi_velocity and self.wf_indices_1based is not None:
            raise Fermi3DError(
                "Options --velocity/--fermi-velocity and --wf are mutually exclusive; "
                "provide at most one."
            )

        if self.color_limits is not None:
            cmin, cmax = self.color_limits
            if cmin >= cmax:
                raise Fermi3DError(
                    f"Invalid color limits ({cmin}, {cmax}): CMIN must be strictly less than CMAX."
                )


@dataclass
class BZPolyhedron3D:
    """Exact 3D 1st Brillouin zone (Wigner-Seitz cell of the reciprocal lattice).

    Attributes:
        vertices_cart: Unique polyhedron vertices in Cartesian **Å^-1**, shape ``(N_v, 3)``.
        faces: List of 1D integer arrays giving CCW-ordered vertex indices for each face.
        edges: List of unique ``(i, j)`` wireframe vertex index pairs.
        halfspaces: Active Bragg half-spaces ``[nx, ny, nz, -d]`` satisfying
            ``n . k + (-d) <= 0`` (unit outward normals), shape ``(M, 4)``.
        recip_vectors: Reciprocal lattice vectors (rows ``b_1, b_2, b_3``) in **Å^-1**,
            shape ``(3, 3)``.
        volume: Exact polyhedron volume in **Å^-3** (matches ``|det(B)|``).
    """

    vertices_cart: np.ndarray
    faces: list[np.ndarray]
    edges: list[tuple[int, int]]
    halfspaces: np.ndarray
    recip_vectors: np.ndarray
    volume: float


@dataclass
class FermiSurfaceMesh:
    """Extracted 3D Fermi-surface triangle mesh for a single crossing band.

    Attributes:
        band_index: 0-based band index.
        vertices: Mesh vertex coordinates, shape ``(N_v, 3)`` — Cartesian **Å^-1**
            when ``bz=True``, or fractional coordinates when ``bz=False``.
        faces: Triangle connectivity indices, shape ``(N_f, 3)``, dtype ``int64``.
        bz: ``True`` if vertices are in Cartesian **Å^-1** clipped to the 1st BZ.
        gamma_centered: Whether fractional coordinates are centered at :math:`\\Gamma`.
        vertex_values: Optional scalar values interpolated at each vertex (e.g.
            Wannier weight or :math:`|\\nabla_{\\mathbf{k}} E|` in **eV·Å**),
            shape ``(N_v,)``.
    """

    band_index: int
    vertices: np.ndarray
    faces: np.ndarray
    bz: bool
    gamma_centered: bool
    vertex_values: np.ndarray | None = None


@dataclass
class Fermi3DShell:
    """Sparse fine-voxel 3D Fermi-surface shell refined around ``fermi_energy``.

    Stores only active fine voxels and active bands in an energy shell around
    :math:`E_F`, avoiding dense :math:`N_x \\times N_y \\times N_z \\times N_W`
    storage while remaining directly usable for high-resolution 3D Fermi-surface
    plotting and future FFT-based nesting calculations.

    Attributes:
        coarse_grid: Guiding coarse 3D mesh ``(nx, ny, nz)``.
        refine: Integer subdivision factors ``(sx, sy, sz)`` (all ``>= 1``).
        fine_grid: Effective fine 3D mesh ``(Nx, Ny, Nz) = (nx*sx, ny*sy, nz*sz)``.
        fermi_energy: Fermi energy in **eV** used to select active voxels.
        shell_window: Energy shell half-window in **eV** around ``fermi_energy``.
        band_indices: Sorted 0-based active band indices, shape ``(N_b,)``.
        num_wann: Total Wannier/band manifold size of the originating system.
        active_voxels: Fine voxel origins ``(ix, iy, iz)`` in ``[0, Nx) x [0, Ny) x [0, Nz)``,
            shape ``(N_vox, 3)``, dtype ``int64``.
        active_point_indices: Sorted unique flat fine-grid corner indices
            ``(ix * Ny + iy) * Nz + iz``, shape ``(N_pts,)``, dtype ``int64``.
        energies: Raw unshifted band energies at ``active_point_indices`` in **eV**,
            shape ``(N_pts, N_b)``, dtype ``float64``.
        weights: Optional Wannier weights at ``active_point_indices``, shape ``(N_pts, N_b)``.
        wf_indices_0based: Optional 0-based Wannier indices for ``weights``.
        fermi_velocity: Optional :math:`|\\nabla_{\\mathbf{k}} E|` in **eV·Å**,
            shape ``(N_pts, N_b)``.
        lattice_vectors: Real-space lattice vectors (rows in **Å**), shape ``(3, 3)``,
            stored for ``.npz`` system-consistency verification.
        recip_vectors: Reciprocal lattice vectors (rows in **Å^-1**), shape ``(3, 3)``.
        atom_symbols: Atomic species symbols in unit-cell order (consistency fingerprint).
        atom_frac_coords: Atomic fractional coordinates, shape ``(N_atoms, 3)``.
        spinors: Spinor/SOC flag of the originating system (consistency fingerprint).
        source_hr: Optional originating ``_hr.dat`` path string.
        source_wout: Optional originating ``.wout`` path string.
        bz_polyhedron: Optional cached 3D 1st Brillouin zone polyhedron.
        meshes: Cached extracted :class:`FermiSurfaceMesh` dict keyed by 0-based band index.
    """

    coarse_grid: tuple[int, int, int]
    refine: tuple[int, int, int]
    fine_grid: tuple[int, int, int]
    fermi_energy: float
    shell_window: float
    band_indices: np.ndarray
    num_wann: int
    active_voxels: np.ndarray
    active_point_indices: np.ndarray
    energies: np.ndarray
    weights: np.ndarray | None = None
    wf_indices_0based: tuple[int, ...] | None = None
    fermi_velocity: np.ndarray | None = None
    lattice_vectors: np.ndarray | None = None
    recip_vectors: np.ndarray | None = None
    atom_symbols: tuple[str, ...] = ()
    atom_frac_coords: np.ndarray | None = None
    spinors: bool | None = None
    source_hr: str | None = None
    source_wout: str | None = None
    bz_polyhedron: BZPolyhedron3D | None = None
    meshes: dict[int, FermiSurfaceMesh] = field(default_factory=dict)

    @property
    def n_voxels_total(self) -> int:
        """Total voxels in the effective fine grid."""
        return self.fine_grid[0] * self.fine_grid[1] * self.fine_grid[2]

    @property
    def n_voxels_active(self) -> int:
        """Number of stored active fine voxels."""
        return int(self.active_voxels.shape[0])

    @property
    def n_points_active(self) -> int:
        """Number of unique fine k-points stored in the shell."""
        return int(self.active_point_indices.size)

    @property
    def active_fraction(self) -> float:
        """Fraction of the fine 3D BZ occupied by active voxels."""
        tot = self.n_voxels_total
        return float(self.n_voxels_active) / float(tot) if tot > 0 else 0.0

    def shifted_energies(self, fermi_energy: float | None = None) -> np.ndarray:
        """Return derived shifted energies ``E - E_F`` without mutating ``energies``."""
        ef = self.fermi_energy if fermi_energy is None else float(fermi_energy)
        return self.energies - ef

    def crossing_bands(self, fermi_energy: float | None = None) -> list[int]:
        """Return 0-based original band indices whose stored shell energies cross ``fermi_energy``."""
        if self.energies.size == 0:
            return []
        e_rel = self.shifted_energies(fermi_energy)
        b_min = np.min(e_rel, axis=0)
        b_max = np.max(e_rel, axis=0)
        return [
            int(self.band_indices[i])
            for i in range(self.band_indices.size)
            if b_min[i] <= 0.0 <= b_max[i]
        ]

    def trim(
        self,
        window: float | None = None,
        *,
        fermi_energy: float | None = None,
        include_curvature: bool = False,
    ) -> Fermi3DShell:
        """Return a new trimmed :class:`Fermi3DShell` keeping only voxels near ``fermi_energy``.

        A stored fine voxel is retained if any band satisfies
        ``c_min <= E_F + pad`` and ``c_max >= E_F - pad`` across its 8 corners,
        where ``pad = eff_win`` (or ``eff_win + sparse_curv`` when ``include_curvature=True``).
        Unused fine k-points and inactive bands are pruned cleanly without mutating ``self``.

        Args:
            window: Energy half-window in **eV** around ``fermi_energy``. Defaults to
                ``self.shell_window`` when ``None``. Pass ``0.0`` to keep strictly
                Fermi-crossing fine voxels only.
            fermi_energy: Optional Fermi energy override in **eV** (defaults to ``self.fermi_energy``).
            include_curvature: If ``True``, adds the sparse discrete second-difference
                curvature sag bound :math:`\\frac{1}{8}\\sum_\\alpha |\\Delta^2_\\alpha E|`
                (used between stages of cascaded refinement).

        Returns:
            A new :class:`Fermi3DShell` containing only the retained voxels, points, and bands.
        """
        eff_win = self.shell_window if window is None else float(window)
        if eff_win < 0.0:
            raise Fermi3DError(f"trim window must be >= 0.0 eV, got {eff_win}.")
        ef = self.fermi_energy if fermi_energy is None else float(fermi_energy)

        if self.n_voxels_active == 0 or self.n_points_active == 0 or self.energies.shape[1] == 0:
            return Fermi3DShell(
                coarse_grid=self.coarse_grid,
                refine=self.refine,
                fine_grid=self.fine_grid,
                fermi_energy=ef,
                shell_window=eff_win,
                band_indices=self.band_indices.copy(),
                num_wann=self.num_wann,
                active_voxels=self.active_voxels.copy(),
                active_point_indices=self.active_point_indices.copy(),
                energies=self.energies.copy(),
                weights=None if self.weights is None else self.weights.copy(),
                wf_indices_0based=self.wf_indices_0based,
                fermi_velocity=(
                    None if self.fermi_velocity is None else self.fermi_velocity.copy()
                ),
                lattice_vectors=self.lattice_vectors,
                recip_vectors=self.recip_vectors,
                atom_symbols=self.atom_symbols,
                atom_frac_coords=self.atom_frac_coords,
                spinors=self.spinors,
                source_hr=self.source_hr,
                source_wout=self.source_wout,
                bz_polyhedron=self.bz_polyhedron,
            )

        fnx, fny, fnz = self.fine_grid
        vox = self.active_voxels
        cx = vox[:, 0 : 1] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 0]
        cy = vox[:, 1 : 2] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 1]
        cz = vox[:, 2 : 3] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 2]
        corner_flat = ((cx % fnx) * fny + (cy % fny)) * fnz + (cz % fnz)  # (N_vox, 8)

        pos = np.searchsorted(self.active_point_indices, corner_flat)
        if np.any(pos >= self.n_points_active) or not np.array_equal(
            self.active_point_indices[pos], corner_flat
        ):
            raise Fermi3DError(
                "Corrupted Fermi3DShell: one or more active voxel corners are missing "
                "from active_point_indices."
            )

        corners_e = self.energies[pos]  # (N_vox, 8, N_bands)
        c_min = np.min(corners_e, axis=1)  # (N_vox, N_bands)
        c_max = np.max(corners_e, axis=1)  # (N_vox, N_bands)

        if include_curvature:
            pad: np.ndarray | float = eff_win + _sparse_curvature_margin(self, corner_pos=pos)
        else:
            pad = eff_win

        active_vb = (c_min <= ef + pad) & (c_max >= ef - pad)
        keep_vox = np.any(active_vb, axis=1)
        keep_band = np.any(active_vb, axis=0)

        new_band_indices = np.ascontiguousarray(self.band_indices[keep_band], dtype=np.int64)
        if not np.any(keep_vox) or new_band_indices.size == 0:
            return Fermi3DShell(
                coarse_grid=self.coarse_grid,
                refine=self.refine,
                fine_grid=self.fine_grid,
                fermi_energy=ef,
                shell_window=eff_win,
                band_indices=new_band_indices,
                num_wann=self.num_wann,
                active_voxels=np.empty((0, 3), dtype=np.int64),
                active_point_indices=np.empty((0,), dtype=np.int64),
                energies=np.empty((0, new_band_indices.size), dtype=np.float64),
                weights=(
                    np.empty((0, new_band_indices.size), dtype=np.float64)
                    if self.weights is not None
                    else None
                ),
                wf_indices_0based=self.wf_indices_0based,
                fermi_velocity=(
                    np.empty((0, new_band_indices.size), dtype=np.float64)
                    if self.fermi_velocity is not None
                    else None
                ),
                lattice_vectors=self.lattice_vectors,
                recip_vectors=self.recip_vectors,
                atom_symbols=self.atom_symbols,
                atom_frac_coords=self.atom_frac_coords,
                spinors=self.spinors,
                source_hr=self.source_hr,
                source_wout=self.source_wout,
                bz_polyhedron=self.bz_polyhedron,
            )

        new_voxels = np.ascontiguousarray(vox[keep_vox], dtype=np.int64)
        new_point_indices = np.unique(corner_flat[keep_vox].ravel()).astype(np.int64)
        old_pt_pos = np.searchsorted(self.active_point_indices, new_point_indices)

        new_energies = np.ascontiguousarray(
            self.energies[old_pt_pos][:, keep_band], dtype=np.float64
        )
        new_weights = (
            np.ascontiguousarray(self.weights[old_pt_pos][:, keep_band], dtype=np.float64)
            if self.weights is not None
            else None
        )
        new_vel = (
            np.ascontiguousarray(
                self.fermi_velocity[old_pt_pos][:, keep_band], dtype=np.float64
            )
            if self.fermi_velocity is not None
            else None
        )

        return Fermi3DShell(
            coarse_grid=self.coarse_grid,
            refine=self.refine,
            fine_grid=self.fine_grid,
            fermi_energy=ef,
            shell_window=eff_win,
            band_indices=new_band_indices,
            num_wann=self.num_wann,
            active_voxels=new_voxels,
            active_point_indices=new_point_indices,
            energies=new_energies,
            weights=new_weights,
            wf_indices_0based=self.wf_indices_0based,
            fermi_velocity=new_vel,
            lattice_vectors=self.lattice_vectors,
            recip_vectors=self.recip_vectors,
            atom_symbols=self.atom_symbols,
            atom_frac_coords=self.atom_frac_coords,
            spinors=self.spinors,
            source_hr=self.source_hr,
            source_wout=self.source_wout,
            bz_polyhedron=self.bz_polyhedron,
        )


@dataclass
class Fermi3DResult:
    """Calculated 3D tight-binding band structure on a uniform periodic reciprocal mesh.

    Primary calculation attributes (``k1_1d``, ``k2_1d``, ``k3_1d``, ``energies``,
    ``eigenvectors``, ``fermi_energy``) remain unshifted and are never mutated
    by plotting or export calls. Derived caches (``weights``, ``wf_indices_0based``,
    ``fermi_velocity``, ``bz_polyhedron``, ``meshes``) may be populated or
    updated in :meth:`Fermi3DWorkflow.plot`.

    Attributes:
        k1_1d, k2_1d, k3_1d: Periodic fractional coordinates on ``[0, 1)``
            (``endpoint=False``), shapes ``(nx,)``, ``(ny,)``, ``(nz,)``.
        energies: Raw unshifted band eigenvalues in **eV**, shape
            ``(nx, ny, nz, num_wann)``.
        fermi_energy: Default Fermi energy in **eV** (``0.0`` when unavailable).
        fermi_energy_known: Whether ``fermi_energy`` was resolved explicitly or
            from ``.wout``.
        eigenvectors: Optional complex eigenstates ``eigenvectors[ix, iy, iz, i, n]``,
            shape ``(nx, ny, nz, num_wann, num_wann)``, dtype ``complex128``.
        weights: Optional derived Wannier weights, shape ``(nx, ny, nz, num_wann)``.
        wf_indices_0based: Optional sorted 0-based Wannier indices for ``weights``.
        fermi_velocity: Optional cached :math:`|\\nabla_{\\mathbf{k}} E|` in **eV·Å**,
            shape ``(nx, ny, nz, num_wann)``.
        bz_polyhedron: Optional cached exact 3D 1st Brillouin zone polyhedron.
        meshes: Cached extracted :class:`FermiSurfaceMesh` dict keyed by 0-based
            band index for the most recent plot/extraction state.
    """

    k1_1d: np.ndarray
    k2_1d: np.ndarray
    k3_1d: np.ndarray
    energies: np.ndarray
    fermi_energy: float
    fermi_energy_known: bool
    eigenvectors: np.ndarray | None = None
    weights: np.ndarray | None = None
    wf_indices_0based: tuple[int, ...] | None = None
    fermi_velocity: np.ndarray | None = None
    bz_polyhedron: BZPolyhedron3D | None = None
    meshes: dict[int, FermiSurfaceMesh] = field(default_factory=dict)
    symmetry: Symmetry | None = None
    recip_vectors: np.ndarray | None = None
    bxsf_origin: np.ndarray | None = None
    shell: Fermi3DShell | None = None

    @property
    def grid(self) -> tuple[int, int, int]:
        """Return the 3D mesh shape ``(nx, ny, nz)``."""
        return (self.k1_1d.size, self.k2_1d.size, self.k3_1d.size)

    @property
    def energies_relative(self) -> np.ndarray:
        """Return derived :math:`E_n(\\mathbf{k}) - E_F` in **eV**."""
        return self.energies - self.fermi_energy

    def shifted_energies(self, fermi_energy: float | None = None) -> np.ndarray:
        """Return a derived shifted energy array without mutating ``energies`` or ``fermi_energy``."""
        ef = self.fermi_energy if fermi_energy is None else float(fermi_energy)
        return self.energies - ef

    def crossing_bands(self, fermi_energy: float | None = None) -> list[int]:
        """Return 0-based band indices whose energy range spans ``fermi_energy``."""
        e_rel = self.shifted_energies(fermi_energy)
        b_min = np.min(e_rel, axis=(0, 1, 2))
        b_max = np.max(e_rel, axis=(0, 1, 2))
        return [int(b) for b in range(e_rel.shape[3]) if b_min[b] <= 0.0 <= b_max[b]]


# ---------------------------------------------------------------------------
# Lattice helpers & exact 3D 1st Brillouin zone polyhedron
# ---------------------------------------------------------------------------


def _extract_lattice_vectors(wout: WoutData | None, *, purpose: str) -> np.ndarray:
    """Return real-space lattice vectors (3x3, rows a_1, a_2, a_3 in Å) or raise ``Fermi3DError``."""
    if wout is None or wout.lattice_vectors is None:
        raise Fermi3DError(
            f"A parsed .wout file with real-space lattice vectors is required for {purpose}; "
            "provide --wout or run in a directory containing a .wout file."
        )
    cell = np.asarray(wout.lattice_vectors, dtype=np.float64)
    if cell.shape != (3, 3):
        raise Fermi3DError(f"Expected (3, 3) lattice vectors, got {cell.shape}.")
    return cell


def compute_bz_polyhedron(
    lattice_vectors: np.ndarray,
    *,
    n_shell: int = 2,
    tol: float = 1e-7,
) -> BZPolyhedron3D:
    """Compute the exact 3D 1st Brillouin zone (Wigner-Seitz cell of reciprocal space).

    Uses ``scipy.spatial.HalfspaceIntersection`` on normalized Bragg planes
    :math:`\\hat{\\mathbf{G}} \\cdot \\mathbf{k} - \\frac{1}{2}|\\mathbf{G}| \\le 0`.

    Args:
        lattice_vectors: Real-space lattice vectors (rows in **Å**), shape ``(3, 3)``.
        n_shell: Integer reciprocal shell radius (``n_shell=2`` checks 124 Bragg planes).
        tol: Coplanarity and vertex-deduplication tolerance in **Å^-1**.

    Returns:
        :class:`BZPolyhedron3D` with exact vertices, CCW faces, unique edges,
        active half-spaces, reciprocal lattice matrix, and polyhedron volume.
    """
    cell = np.asarray(lattice_vectors, dtype=np.float64)
    if cell.shape != (3, 3):
        raise Fermi3DError(f"lattice_vectors must have shape (3, 3), got {cell.shape}.")

    recip = 2.0 * np.pi * np.linalg.inv(cell).T

    rng = np.arange(-n_shell, n_shell + 1, dtype=np.int64)
    n1, n2, n3 = np.meshgrid(rng, rng, rng, indexing="ij")
    n_ijk = np.column_stack([n1.ravel(), n2.ravel(), n3.ravel()])
    nonzero = np.any(n_ijk != 0, axis=1)
    g_vecs = n_ijk[nonzero] @ recip  # (M, 3) in Ang^-1

    g_norms = np.linalg.norm(g_vecs, axis=1)
    order = np.argsort(g_norms)
    g_vecs = g_vecs[order]
    g_norms = g_norms[order]

    # Normalized half-space inequalities: n_hat . k + (-0.5 * |G|) <= 0
    normals = g_vecs / g_norms[:, np.newaxis]
    offsets = -0.5 * g_norms
    all_halfspaces = np.column_stack([normals, offsets])

    try:
        hs = HalfspaceIntersection(all_halfspaces, np.zeros(3, dtype=np.float64))
    except Exception as exc:
        raise Fermi3DError(f"Failed to construct 3D 1st Brillouin zone polyhedron: {exc}") from exc

    raw_verts = np.asarray(hs.intersections, dtype=np.float64)

    # Deduplicate vertices within `tol`.
    unique_verts: list[np.ndarray] = []
    for v in raw_verts:
        if not any(np.linalg.norm(v - u) < tol for u in unique_verts):
            unique_verts.append(v)
    vertices = np.asarray(unique_verts, dtype=np.float64)

    # Extract active polygonal faces (ordered CCW around outward normal) and unique edges.
    faces: list[np.ndarray] = []
    active_hs_list: list[np.ndarray] = []
    edge_set: set[tuple[int, int]] = set()
    volume = 0.0

    for h in all_halfspaces:
        n_hat = h[:3]
        d = -h[3]  # distance from origin to plane along outward normal (> 0)
        dist = vertices @ n_hat - d
        on_plane = np.flatnonzero(np.abs(dist) < tol * 10.0)
        if on_plane.size < 3:
            continue

        pts = vertices[on_plane]
        centroid = np.mean(pts, axis=0)

        # Build local orthonormal tangent basis (u, v) right-handed with n_hat.
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_axis = np.cross(n_hat, ref)
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(n_hat, u_axis)

        rel = pts - centroid
        angles = np.arctan2(rel @ v_axis, rel @ u_axis)
        ccw_order = np.argsort(angles)
        face_idx = on_plane[ccw_order]

        faces.append(face_idx)
        active_hs_list.append(h)

        # Compute polygonal face area and add pyramid contribution to polyhedron volume.
        ordered_pts = vertices[face_idx]
        p0 = ordered_pts[0]
        tri_cross = np.cross(ordered_pts[1:-1] - p0, ordered_pts[2:] - p0)
        face_area = 0.5 * float(np.sum(tri_cross @ n_hat))
        volume += (1.0 / 3.0) * d * abs(face_area)

        m = face_idx.size
        for k in range(m):
            a = int(face_idx[k])
            b = int(face_idx[(k + 1) % m])
            edge_set.add((a, b) if a < b else (b, a))

    if not faces:
        raise Fermi3DError("Constructed 3D 1st Brillouin zone has no valid faces.")

    return BZPolyhedron3D(
        vertices_cart=vertices,
        faces=faces,
        edges=sorted(edge_set),
        halfspaces=np.asarray(active_hs_list, dtype=np.float64),
        recip_vectors=recip,
        volume=volume,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy vectorized Marching Tetrahedra & 3D half-space triangle clipping
# ---------------------------------------------------------------------------


def _pad_periodic_3d(arr: np.ndarray) -> np.ndarray:
    """Wrap periodic axis-0 endpoints onto ``(nx+1, ny+1, nz+1, ...)``."""
    padded = np.concatenate([arr, arr[:1, :, :]], axis=0)
    padded = np.concatenate([padded, padded[:, :1, :]], axis=1)
    padded = np.concatenate([padded, padded[:, :, :1]], axis=2)
    return padded


def _clip_triangles_halfspace(
    tris: np.ndarray,
    normal: np.ndarray,
    offset: float,
    scalars: np.ndarray | None = None,
    *,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Clip a batch of 3D triangles against ``normal . x + offset <= 0``.

    Args:
        tris: Triangle vertex coordinates, shape ``(M, 3, 3)``.
        normal: Half-space outward normal, shape ``(3,)``.
        offset: Half-space offset ``-d`` (so inside is ``normal . x + offset <= 0``).
        scalars: Optional per-vertex scalar values, shape ``(M, 3)``.

    Returns:
        Clipped ``(new_tris, new_scalars)``.
    """
    if tris.shape[0] == 0:
        return tris, scalars

    signed = np.einsum("ijk,k->ij", tris, normal) + offset  # (M, 3)
    inside = signed <= tol
    n_in = np.sum(inside, axis=1)

    out_tris: list[np.ndarray] = []
    out_sc: list[np.ndarray] = []

    # Case 1: all 3 vertices inside -> keep untouched.
    keep_all = n_in == 3
    if np.any(keep_all):
        out_tris.append(tris[keep_all])
        if scalars is not None:
            out_sc.append(scalars[keep_all])

    # Case 2: exactly 1 vertex inside -> 1 clipped triangle.
    idx1 = np.flatnonzero(n_in == 1)
    if idx1.size > 0:
        t1 = tris[idx1]
        s1 = signed[idx1]
        in1 = inside[idx1]
        sc1 = scalars[idx1] if scalars is not None else None

        # Rotate each triangle so vertex 0 is the lone inside vertex (preserves winding).
        rot = np.argmax(in1, axis=1)  # 0, 1, or 2
        row_idx = np.arange(idx1.size)[:, np.newaxis]
        perm = (rot[:, np.newaxis] + np.array([0, 1, 2])) % 3
        t1 = t1[row_idx, perm]
        s1 = s1[row_idx, perm]
        if sc1 is not None:
            sc1 = sc1[row_idx, perm]

        denom01 = s1[:, 0] - s1[:, 1]
        denom02 = s1[:, 0] - s1[:, 2]
        w01 = np.where(np.abs(denom01) > 1e-15, s1[:, 0] / denom01, 0.0)
        w02 = np.where(np.abs(denom02) > 1e-15, s1[:, 0] / denom02, 0.0)
        w01 = np.clip(w01, 0.0, 1.0)
        w02 = np.clip(w02, 0.0, 1.0)

        p0 = t1[:, 0]
        p01 = p0 + w01[:, np.newaxis] * (t1[:, 1] - p0)
        p02 = p0 + w02[:, np.newaxis] * (t1[:, 2] - p0)
        out_tris.append(np.stack([p0, p01, p02], axis=1))

        if sc1 is not None:
            v0 = sc1[:, 0]
            v01 = v0 + w01 * (sc1[:, 1] - v0)
            v02 = v0 + w02 * (sc1[:, 2] - v0)
            out_sc.append(np.stack([v0, v01, v02], axis=1))

    # Case 3: exactly 2 vertices inside -> 1 quad split into 2 clipped triangles.
    idx2 = np.flatnonzero(n_in == 2)
    if idx2.size > 0:
        t2 = tris[idx2]
        s2 = signed[idx2]
        in2 = inside[idx2]
        sc2 = scalars[idx2] if scalars is not None else None

        # Rotate each triangle so vertex 2 is the lone OUTSIDE vertex (preserves winding).
        out_pos = np.argmin(in2, axis=1)  # 0, 1, or 2
        row_idx = np.arange(idx2.size)[:, np.newaxis]
        perm = (out_pos[:, np.newaxis] + np.array([1, 2, 0])) % 3
        t2 = t2[row_idx, perm]
        s2 = s2[row_idx, perm]
        if sc2 is not None:
            sc2 = sc2[row_idx, perm]

        # Vertices 0 and 1 are inside; vertex 2 is outside.
        denom02 = s2[:, 0] - s2[:, 2]
        denom12 = s2[:, 1] - s2[:, 2]
        w02 = np.where(np.abs(denom02) > 1e-15, s2[:, 0] / denom02, 0.0)
        w12 = np.where(np.abs(denom12) > 1e-15, s2[:, 1] / denom12, 0.0)
        w02 = np.clip(w02, 0.0, 1.0)
        w12 = np.clip(w12, 0.0, 1.0)

        p0 = t2[:, 0]
        p1 = t2[:, 1]
        p2 = t2[:, 2]
        p02 = p0 + w02[:, np.newaxis] * (p2 - p0)
        p12 = p1 + w12[:, np.newaxis] * (p2 - p1)

        out_tris.append(np.stack([p0, p1, p12], axis=1))
        out_tris.append(np.stack([p0, p12, p02], axis=1))

        if sc2 is not None:
            v0 = sc2[:, 0]
            v1 = sc2[:, 1]
            v2 = sc2[:, 2]
            v02 = v0 + w02 * (v2 - v0)
            v12 = v1 + w12 * (v2 - v1)
            out_sc.append(np.stack([v0, v1, v12], axis=1))
            out_sc.append(np.stack([v0, v12, v02], axis=1))

    if not out_tris:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalars is not None else None
        return empty_t, empty_s

    merged_t = np.concatenate(out_tris, axis=0)
    merged_s = np.concatenate(out_sc, axis=0) if scalars is not None else None
    return merged_t, merged_s


def _marching_tetrahedra_from_active_voxels(
    active: np.ndarray,
    act_e: np.ndarray,
    grid_shape: tuple[int, int, int],
    act_sc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run vectorized 6-tet Kuhn Marching Tetrahedra on active voxels only.

    Args:
        active: Integer voxel origins ``(ix, iy, iz)``, shape ``(N_act, 3)``.
        act_e: Shifted energies ``E - E_F`` at the 8 voxel corners, shape ``(N_act, 8)``.
        grid_shape: Periodic mesh dimensions ``(nx, ny, nz)``.
        act_sc: Optional scalar values at the 8 voxel corners, shape ``(N_act, 8)``.

    Returns:
        ``(tris_frac, tri_scalars)`` where ``tris_frac`` has shape ``(M, 3, 3)`` in
        fractional ``[0, 1]^3`` and ``tri_scalars`` has shape ``(M, 3)`` or ``None``.
    """
    if active.shape[0] == 0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if act_sc is not None else None
        return empty_t, empty_s

    nx, ny, nz = grid_shape
    # Deterministic infinitesimal perturbation prevents exact zero-vertex degeneracies.
    act_e_nz = np.where(act_e == 0.0, 1e-14, act_e)
    tet_e = act_e_nz[:, _KUHN_TETS].reshape(-1, 4)

    scale = np.array([1.0 / nx, 1.0 / ny, 1.0 / nz], dtype=np.float64)
    tet_offsets = _CUBE_CORNER_OFFSETS[_KUHN_TETS]  # (6, 4, 3)
    tet_coords = (
        active[:, np.newaxis, np.newaxis, :] + tet_offsets[np.newaxis, :, :, :]
    ).reshape(-1, 4, 3) * scale

    tet_sc: np.ndarray | None = None
    if act_sc is not None:
        tet_sc = act_sc[:, _KUHN_TETS].reshape(-1, 4)

    pos_bits = tet_e > 0.0
    masks = (
        pos_bits[:, 0].astype(np.int64)
        | (pos_bits[:, 1].astype(np.int64) << 1)
        | (pos_bits[:, 2].astype(np.int64) << 2)
        | (pos_bits[:, 3].astype(np.int64) << 3)
    )

    out_tris: list[np.ndarray] = []
    out_sc: list[np.ndarray] = []

    def _interp_edge(
        t_idx: np.ndarray, a: int, b: int
    ) -> tuple[np.ndarray, np.ndarray | None]:
        ea = tet_e[t_idx, a]
        eb = tet_e[t_idx, b]
        w = np.clip(ea / (ea - eb), 0.0, 1.0)
        pts = tet_coords[t_idx, a] + w[:, np.newaxis] * (
            tet_coords[t_idx, b] - tet_coords[t_idx, a]
        )
        if tet_sc is not None:
            sc_val = tet_sc[t_idx, a] + w * (tet_sc[t_idx, b] - tet_sc[t_idx, a])
        else:
            sc_val = None
        return pts, sc_val

    def _orient_triangles(
        tri_pts: np.ndarray,
        t_idx: np.ndarray,
        tri_sc: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Orient triangle normals toward the positive (E > E_F) side of each tetrahedron."""
        pos_mask = tet_e[t_idx] > 0.0  # (K, 4)
        pos_cnt = np.sum(pos_mask, axis=1, keepdims=True)
        neg_cnt = 4 - pos_cnt
        coords = tet_coords[t_idx]  # (K, 4, 3)
        pos_center = np.sum(coords * pos_mask[:, :, np.newaxis], axis=1) / pos_cnt
        neg_center = np.sum(coords * (~pos_mask)[:, :, np.newaxis], axis=1) / neg_cnt
        outward_dir = pos_center - neg_center

        normals = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
        flip = np.einsum("ij,ij->i", normals, outward_dir) < 0.0
        if np.any(flip):
            tri_pts = tri_pts.copy()
            tri_pts[flip, 1], tri_pts[flip, 2] = (
                tri_pts[flip, 2].copy(),
                tri_pts[flip, 1].copy(),
            )
            if tri_sc is not None:
                tri_sc = tri_sc.copy()
                tri_sc[flip, 1], tri_sc[flip, 2] = (
                    tri_sc[flip, 2].copy(),
                    tri_sc[flip, 1].copy(),
                )
        return tri_pts, tri_sc

    for mask, edges in _MT_ONE_TRI.items():
        t_idx = np.flatnonzero(masks == mask)
        if t_idx.size == 0:
            continue
        p0, s0 = _interp_edge(t_idx, *edges[0])
        p1, s1 = _interp_edge(t_idx, *edges[1])
        p2, s2 = _interp_edge(t_idx, *edges[2])
        tri = np.stack([p0, p1, p2], axis=1)
        sc = np.stack([s0, s1, s2], axis=1) if s0 is not None else None  # type: ignore[list-item]
        tri, sc = _orient_triangles(tri, t_idx, sc)
        out_tris.append(tri)
        if sc is not None:
            out_sc.append(sc)

    for mask, edges in _MT_TWO_TRI.items():
        t_idx = np.flatnonzero(masks == mask)
        if t_idx.size == 0:
            continue
        p0, s0 = _interp_edge(t_idx, *edges[0])
        p1, s1 = _interp_edge(t_idx, *edges[1])
        p2, s2 = _interp_edge(t_idx, *edges[2])
        p3, s3 = _interp_edge(t_idx, *edges[3])

        tri_a = np.stack([p0, p1, p2], axis=1)
        tri_b = np.stack([p0, p2, p3], axis=1)
        sc_a = np.stack([s0, s1, s2], axis=1) if s0 is not None else None  # type: ignore[list-item]
        sc_b = np.stack([s0, s2, s3], axis=1) if s0 is not None else None  # type: ignore[list-item]

        tri_a, sc_a = _orient_triangles(tri_a, t_idx, sc_a)
        tri_b, sc_b = _orient_triangles(tri_b, t_idx, sc_b)
        out_tris.append(tri_a)
        out_tris.append(tri_b)
        if sc_a is not None and sc_b is not None:
            out_sc.append(sc_a)
            out_sc.append(sc_b)

    if not out_tris:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if act_sc is not None else None
        return empty_t, empty_s

    all_tris = np.concatenate(out_tris, axis=0)
    all_sc = np.concatenate(out_sc, axis=0) if act_sc is not None else None
    return all_tris, all_sc


def _marching_tetrahedra_unit_cell(
    e_rel_3d: np.ndarray,
    scalar_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract oriented isosurface triangles at ``e_rel_3d == 0`` on periodic ``[0, 1]^3``."""
    nx, ny, nz = e_rel_3d.shape
    if float(np.min(e_rel_3d)) > 0.0 or float(np.max(e_rel_3d)) < 0.0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
        return empty_t, empty_s

    e_pad = _pad_periodic_3d(e_rel_3d)
    s_pad = _pad_periodic_3d(scalar_3d) if scalar_3d is not None else None

    corners_e = np.empty((nx, ny, nz, 8), dtype=np.float64)
    for c, (dx, dy, dz) in enumerate(_CUBE_CORNER_OFFSETS):
        corners_e[..., c] = e_pad[dx : dx + nx, dy : dy + ny, dz : dz + nz]

    v_min = np.min(corners_e, axis=-1)
    v_max = np.max(corners_e, axis=-1)
    active = np.argwhere((v_min <= 0.0) & (v_max >= 0.0))  # (N_act, 3)
    if active.shape[0] == 0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
        return empty_t, empty_s

    ix, iy, iz = active[:, 0], active[:, 1], active[:, 2]
    act_e = corners_e[ix, iy, iz]
    act_sc: np.ndarray | None = None
    if s_pad is not None:
        act_sc = np.empty((active.shape[0], 8), dtype=np.float64)
        for c, (dx, dy, dz) in enumerate(_CUBE_CORNER_OFFSETS):
            act_sc[:, c] = s_pad[ix + dx, iy + dy, iz + dz]

    return _marching_tetrahedra_from_active_voxels(active, act_e, (nx, ny, nz), act_sc=act_sc)


def _marching_tetrahedra_sparse_shell(
    shell: Fermi3DShell,
    band_col: int,
    *,
    fermi_energy: float | None = None,
    scalar_col: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract oriented isosurface triangles directly from a sparse :class:`Fermi3DShell`."""
    if shell.n_voxels_active == 0 or shell.n_points_active == 0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_col is not None else None
        return empty_t, empty_s

    ef = shell.fermi_energy if fermi_energy is None else float(fermi_energy)
    e_rel = shell.energies[:, band_col] - ef
    if float(np.min(e_rel)) > 0.0 or float(np.max(e_rel)) < 0.0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_col is not None else None
        return empty_t, empty_s

    nx, ny, nz = shell.fine_grid
    vox = shell.active_voxels
    ix = vox[:, 0 : 1] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 0]
    iy = vox[:, 1 : 2] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 1]
    iz = vox[:, 2 : 3] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 2]
    corner_flat = ((ix % nx) * ny + (iy % ny)) * nz + (iz % nz)  # (N_vox, 8)

    pos = np.searchsorted(shell.active_point_indices, corner_flat)
    if np.any(pos >= shell.n_points_active) or not np.array_equal(
        shell.active_point_indices[pos], corner_flat
    ):
        raise Fermi3DError(
            "Corrupted Fermi3DShell: one or more active voxel corners are missing "
            "from active_point_indices."
        )

    corners_e = e_rel[pos]  # (N_vox, 8)
    straddle = (np.min(corners_e, axis=1) <= 0.0) & (np.max(corners_e, axis=1) >= 0.0)
    if not np.any(straddle):
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_col is not None else None
        return empty_t, empty_s

    act_vox = vox[straddle]
    act_e = corners_e[straddle]
    act_sc = scalar_col[pos[straddle]] if scalar_col is not None else None
    return _marching_tetrahedra_from_active_voxels(act_vox, act_e, (nx, ny, nz), act_sc=act_sc)


def _triangles_to_indexed_mesh(
    tris: np.ndarray,
    tri_scalars: np.ndarray | None,
    *,
    band_index: int,
    bz: bool,
    gamma_centered: bool,
) -> FermiSurfaceMesh:
    """Convert raw triangle soups ``(M, 3, 3)`` into a deduplicated indexed :class:`FermiSurfaceMesh`."""
    m = tris.shape[0]
    if m == 0:
        return FermiSurfaceMesh(
            band_index=band_index,
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            bz=bz,
            gamma_centered=gamma_centered,
            vertex_values=np.empty((0,), dtype=np.float64) if tri_scalars is not None else None,
        )

    flat_verts = tris.reshape(-1, 3)
    # Quantize coordinates to 1e-8 for fast deterministic vertex welding.
    quant = np.round(flat_verts * 1e8).astype(np.int64)
    _, unique_idx, inv_idx = np.unique(quant, axis=0, return_index=True, return_inverse=True)

    vertices = flat_verts[unique_idx]
    faces = inv_idx.reshape(m, 3).astype(np.int64)

    vertex_values: np.ndarray | None = None
    if tri_scalars is not None:
        flat_sc = tri_scalars.reshape(-1)
        vertex_values = flat_sc[unique_idx]

    return FermiSurfaceMesh(
        band_index=band_index,
        vertices=vertices,
        faces=faces,
        bz=bz,
        gamma_centered=gamma_centered,
        vertex_values=vertex_values,
    )


def _clip_and_index_unit_cell_triangles(
    tris_frac: np.ndarray,
    tri_sc: np.ndarray | None,
    *,
    band_index: int,
    bz: bool = False,
    gamma_centered: bool = False,
    bz_polyhedron: BZPolyhedron3D | None = None,
    lattice_vectors: np.ndarray | None = None,
) -> FermiSurfaceMesh:
    """Tile/clip unit-cell triangles into the 1st BZ or fractional box and index vertices."""
    if bz:
        if bz_polyhedron is None:
            if lattice_vectors is None:
                raise Fermi3DError(
                    "bz=True requires either bz_polyhedron or lattice_vectors."
                )
            bz_polyhedron = compute_bz_polyhedron(lattice_vectors)

        if tris_frac.shape[0] == 0:
            return _triangles_to_indexed_mesh(
                tris_frac, tri_sc, band_index=band_index, bz=True, gamma_centered=True
            )

        recip = bz_polyhedron.recip_vectors
        recip_inv = np.linalg.inv(recip)
        bz_frac = bz_polyhedron.vertices_cart @ recip_inv
        lo = np.floor(np.min(bz_frac, axis=0) - 1e-6).astype(np.int64)
        hi = np.floor(np.max(bz_frac, axis=0) + 1e-6).astype(np.int64)

        tiled_tris: list[np.ndarray] = []
        tiled_sc: list[np.ndarray] = []
        for sx in range(int(lo[0]), int(hi[0]) + 1):
            for sy in range(int(lo[1]), int(hi[1]) + 1):
                for sz in range(int(lo[2]), int(hi[2]) + 1):
                    shift = np.array([sx, sy, sz], dtype=np.float64)
                    t_cart = (tris_frac + shift) @ recip
                    s_copy = tri_sc
                    for h in bz_polyhedron.halfspaces:
                        t_cart, s_copy = _clip_triangles_halfspace(
                            t_cart, h[:3], float(h[3]), s_copy
                        )
                        if t_cart.shape[0] == 0:
                            break
                    if t_cart.shape[0] > 0:
                        tiled_tris.append(t_cart)
                        if s_copy is not None:
                            tiled_sc.append(s_copy)

        if not tiled_tris:
            empty_t = np.empty((0, 3, 3), dtype=np.float64)
            empty_s = np.empty((0, 3), dtype=np.float64) if tri_sc is not None else None
            return _triangles_to_indexed_mesh(
                empty_t, empty_s, band_index=band_index, bz=True, gamma_centered=True
            )

        merged_t = np.concatenate(tiled_tris, axis=0)
        merged_s = np.concatenate(tiled_sc, axis=0) if tri_sc is not None else None
        return _triangles_to_indexed_mesh(
            merged_t, merged_s, band_index=band_index, bz=True, gamma_centered=True
        )

    if gamma_centered:
        if tris_frac.shape[0] == 0:
            return _triangles_to_indexed_mesh(
                tris_frac, tri_sc, band_index=band_index, bz=False, gamma_centered=True
            )

        box_halfspaces = np.array(
            [
                [1.0, 0.0, 0.0, -0.5],
                [-1.0, 0.0, 0.0, -0.5],
                [0.0, 1.0, 0.0, -0.5],
                [0.0, -1.0, 0.0, -0.5],
                [0.0, 0.0, 1.0, -0.5],
                [0.0, 0.0, -1.0, -0.5],
            ],
            dtype=np.float64,
        )
        tiled_tris = []
        tiled_sc = []
        for sx in (-1, 0):
            for sy in (-1, 0):
                for sz in (-1, 0):
                    t_shifted = tris_frac + np.array([sx, sy, sz], dtype=np.float64)
                    s_copy = tri_sc
                    for h in box_halfspaces:
                        t_shifted, s_copy = _clip_triangles_halfspace(
                            t_shifted, h[:3], float(h[3]), s_copy
                        )
                        if t_shifted.shape[0] == 0:
                            break
                    if t_shifted.shape[0] > 0:
                        tiled_tris.append(t_shifted)
                        if s_copy is not None:
                            tiled_sc.append(s_copy)

        if not tiled_tris:
            empty_t = np.empty((0, 3, 3), dtype=np.float64)
            empty_s = np.empty((0, 3), dtype=np.float64) if tri_sc is not None else None
            return _triangles_to_indexed_mesh(
                empty_t, empty_s, band_index=band_index, bz=False, gamma_centered=True
            )

        merged_t = np.concatenate(tiled_tris, axis=0)
        merged_s = np.concatenate(tiled_sc, axis=0) if tri_sc is not None else None
        return _triangles_to_indexed_mesh(
            merged_t, merged_s, band_index=band_index, bz=False, gamma_centered=True
        )

    return _triangles_to_indexed_mesh(
        tris_frac, tri_sc, band_index=band_index, bz=False, gamma_centered=False
    )


def extract_isosurface_mesh(
    e_rel_3d: np.ndarray,
    *,
    band_index: int,
    scalar_3d: np.ndarray | None = None,
    bz: bool = False,
    gamma_centered: bool = False,
    bz_polyhedron: BZPolyhedron3D | None = None,
    lattice_vectors: np.ndarray | None = None,
) -> FermiSurfaceMesh:
    """Extract the 3D Fermi-surface triangle mesh for one band at ``e_rel_3d == 0``."""
    tris_frac, tri_sc = _marching_tetrahedra_unit_cell(e_rel_3d, scalar_3d=scalar_3d)
    return _clip_and_index_unit_cell_triangles(
        tris_frac,
        tri_sc,
        band_index=band_index,
        bz=bz,
        gamma_centered=gamma_centered,
        bz_polyhedron=bz_polyhedron,
        lattice_vectors=lattice_vectors,
    )


def extract_shell_isosurface_mesh(
    shell: Fermi3DShell,
    *,
    band_col: int,
    fermi_energy: float | None = None,
    scalar_col: np.ndarray | None = None,
    bz: bool = False,
    gamma_centered: bool = False,
    bz_polyhedron: BZPolyhedron3D | None = None,
    lattice_vectors: np.ndarray | None = None,
) -> FermiSurfaceMesh:
    """Extract the 3D Fermi-surface triangle mesh for one active band from a sparse :class:`Fermi3DShell`."""
    tris_frac, tri_sc = _marching_tetrahedra_sparse_shell(
        shell,
        band_col,
        fermi_energy=fermi_energy,
        scalar_col=scalar_col,
    )
    return _clip_and_index_unit_cell_triangles(
        tris_frac,
        tri_sc,
        band_index=int(shell.band_indices[band_col]),
        bz=bz,
        gamma_centered=gamma_centered,
        bz_polyhedron=bz_polyhedron,
        lattice_vectors=lattice_vectors if lattice_vectors is not None else shell.lattice_vectors,
    )


# ---------------------------------------------------------------------------
# XCrySDen / Wannier90 .bxsf exporter
# ---------------------------------------------------------------------------


def write_bxsf(
    path: str | Path,
    result: Fermi3DResult,
    lattice_vectors: np.ndarray,
    *,
    fermi_energy: float | None = None,
    only_crossing: bool = True,
    logger: logging.Logger | None = None,
) -> Path:
    """Export a 3D band grid to an XCrySDen / Wannier90 Band-XSF (``.bxsf``) file.

    Follows the XCrySDen general periodic-grid specification: the periodic
    ``(nx, ny, nz)`` grid on ``[0, 1)^3`` is padded to ``(nx+1, ny+1, nz+1)``
    covering ``[0, 1]^3`` with matching boundary endpoints, and values are
    written in C-order (``iz`` varying fastest) in **eV** with reciprocal
    spanning vectors in **Å^-1** (Wannier90 :math:`2\\pi` convention).

    Args:
        path: Output ``.bxsf`` file path.
        result: Populated :class:`Fermi3DResult` with raw unshifted ``energies``.
        lattice_vectors: Real-space lattice vectors (rows in **Å**), shape ``(3, 3)``.
        fermi_energy: Optional Fermi energy override in **eV** (defaults to ``result.fermi_energy``).
        only_crossing: When ``True`` (default), export only bands that cross ``fermi_energy``;
            when ``False``, export all ``num_wann`` bands.
        logger: Optional logger.

    Returns:
        Resolved output :class:`Path`.
    """
    out_path = Path(path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cell = np.asarray(lattice_vectors, dtype=np.float64)
    if cell.shape != (3, 3):
        raise Fermi3DError(f"lattice_vectors must have shape (3, 3), got {cell.shape}.")
    recip = 2.0 * np.pi * np.linalg.inv(cell).T

    ef = result.fermi_energy if fermi_energy is None else float(fermi_energy)
    num_wann = result.energies.shape[3]

    if only_crossing:
        band_indices = result.crossing_bands(ef)
        if not band_indices:
            if logger is not None:
                logger.warning(
                    "No bands cross E_F=%.4f eV; exporting all %d bands to %s instead.",
                    ef,
                    num_wann,
                    out_path,
                )
            band_indices = list(range(num_wann))
    else:
        band_indices = list(range(num_wann))

    nx, ny, nz = result.grid
    nxp, nyp, nzp = nx + 1, ny + 1, nz + 1

    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("BEGIN_INFO\n")
        fh.write("  #\n")
        fh.write("  # Band-XSF file generated by qm-wannier (fermi3D)\n")
        fh.write("  # Energies in eV; reciprocal spanning vectors in Ang^-1 (2*pi convention)\n")
        fh.write("  #\n")
        fh.write(f"  Fermi Energy: {ef:14.8f}\n")
        fh.write("END_INFO\n\n")
        fh.write("BEGIN_BLOCK_BANDGRID_3D\n")
        fh.write("  qm_wannier_fermi3D\n")
        fh.write("  BEGIN_BANDGRID_3D_fermi_surface\n")
        fh.write(f"    {len(band_indices)}\n")
        fh.write(f"    {nxp}  {nyp}  {nzp}\n")
        fh.write("    0.00000000  0.00000000  0.00000000\n")
        for row in recip:
            fh.write(f"    {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}\n")

        for b in band_indices:
            fh.write(f"    BAND: {b + 1:6d}\n")
            padded = _pad_periodic_3d(result.energies[:, :, :, b])
            flat = padded.ravel(order="C")
            for start in range(0, flat.size, 6):
                chunk = flat[start : start + 6]
                fh.write("      " + " ".join(f"{val:14.8f}" for val in chunk) + "\n")

        fh.write("  END_BANDGRID_3D\n")
        fh.write("END_BLOCK_BANDGRID_3D\n")

    if logger is not None:
        logger.info(
            "Exported .bxsf file to %s (%d/%d bands, general grid %dx%dx%d, E_F=%.4f eV).",
            out_path,
            len(band_indices),
            num_wann,
            nxp,
            nyp,
            nzp,
            ef,
        )
    return out_path


def read_bxsf(
    path: str | Path,
    *,
    verbosity: int = 0,
    logger: logging.Logger | None = None,
) -> Fermi3DResult:
    """Read an XCrySDen / Wannier90 ``.bxsf`` file and populate a :class:`Fermi3DResult`.

    Converts the XCrySDen general periodic grid ``(nx+1, ny+1, nz+1)`` on
    ``[0, 1]^3`` into the internal periodic ``(nx, ny, nz)`` grid on ``[0, 1)^3``
    (verifying boundary periodicity and logging a warning if the boundary faces
    do not wrap cleanly). Energies are read in **eV** and reciprocal spanning
    vectors in **Å^-1** (stored on ``result.recip_vectors``).
    """
    log = configure_logging(verbosity, logger=logger)
    file_path = Path(path)
    if not file_path.is_file():
        raise Fermi3DError(f".bxsf file not found: {file_path}")

    log.info("Reading .bxsf file: %s", file_path)
    raw_lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()

    fermi_energy: float | None = None
    in_info = False
    bandgrid_start: int | None = None

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        upper = stripped.upper()
        if upper.startswith("BEGIN_INFO"):
            in_info = True
            continue
        if upper.startswith("END_INFO"):
            in_info = False
            continue
        if in_info and upper.startswith("FERMI ENERGY"):
            parts = stripped.split(":", 1)
            if len(parts) == 2:
                try:
                    fermi_energy = float(parts[1].strip().split()[0])
                except ValueError as exc:
                    raise Fermi3DError(
                        f"{file_path}: failed to parse Fermi Energy line {stripped!r}."
                    ) from exc
            continue
        if upper.startswith("BEGIN_BANDGRID_3D"):
            bandgrid_start = idx + 1
            break

    if bandgrid_start is None:
        raise Fermi3DError(
            f"{file_path}: missing 'BEGIN_BANDGRID_3D' section in .bxsf file."
        )

    # Collect non-empty, non-comment lines inside BEGIN_BANDGRID_3D ... END_BANDGRID_3D.
    body_lines: list[str] = []
    for line in raw_lines[bandgrid_start:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.upper().startswith("END_BANDGRID_3D"):
            break
        body_lines.append(stripped)

    if len(body_lines) < 7:
        raise Fermi3DError(f"{file_path}: truncated BANDGRID_3D header in .bxsf file.")

    try:
        nbands = int(body_lines[0].split()[0])
        nxp, nyp, nzp = (int(tok) for tok in body_lines[1].split()[:3])
        _origin = np.array([float(tok) for tok in body_lines[2].split()[:3]], dtype=np.float64)
        b1 = [float(tok) for tok in body_lines[3].split()[:3]]
        b2 = [float(tok) for tok in body_lines[4].split()[:3]]
        b3 = [float(tok) for tok in body_lines[5].split()[:3]]
    except (ValueError, IndexError) as exc:
        raise Fermi3DError(
            f"{file_path}: malformed BANDGRID_3D header in .bxsf file."
        ) from exc

    if nbands < 1 or nxp < 2 or nyp < 2 or nzp < 2:
        raise Fermi3DError(
            f"{file_path}: invalid BANDGRID_3D dimensions nbands={nbands}, grid=({nxp}, {nyp}, {nzp})."
        )

    recip_vectors = np.array([b1, b2, b3], dtype=np.float64)
    n_pts_gen = nxp * nyp * nzp

    # Parse BAND: blocks.
    band_chunks: list[list[str]] = []
    current_tokens: list[str] | None = None
    for line in body_lines[6:]:
        if line.upper().startswith("BAND:"):
            if current_tokens is not None:
                band_chunks.append(current_tokens)
            current_tokens = []
        else:
            if current_tokens is None:
                raise Fermi3DError(
                    f"{file_path}: encountered numeric data before first 'BAND:' header."
                )
            current_tokens.append(line)
    if current_tokens is not None:
        band_chunks.append(current_tokens)

    if len(band_chunks) != nbands:
        raise Fermi3DError(
            f"{file_path}: header declares {nbands} bands, but found {len(band_chunks)} 'BAND:' blocks."
        )

    raw_energies = np.empty((nxp, nyp, nzp, nbands), dtype=np.float64)
    for b_idx, chunk_lines in enumerate(band_chunks):
        vals = np.fromstring(" ".join(chunk_lines), dtype=np.float64, sep=" ")
        if vals.size != n_pts_gen:
            raise Fermi3DError(
                f"{file_path}: band {b_idx + 1} contains {vals.size} values, "
                f"expected {nxp}*{nyp}*{nzp}={n_pts_gen}."
            )
        raw_energies[:, :, :, b_idx] = vals.reshape((nxp, nyp, nzp), order="C")

    # Verify periodic boundary wrap on the general grid before trimming to [0, 1)^3.
    wrap_err = max(
        float(np.max(np.abs(raw_energies[0, :, :, :] - raw_energies[-1, :, :, :]))),
        float(np.max(np.abs(raw_energies[:, 0, :, :] - raw_energies[:, -1, :, :]))),
        float(np.max(np.abs(raw_energies[:, :, 0, :] - raw_energies[:, :, -1, :]))),
    )
    if wrap_err > 1e-3:
        log.warning(
            "%s: general grid boundaries differ by %.3e eV (expected periodic endpoints).",
            file_path,
            wrap_err,
        )

    nx, ny, nz = nxp - 1, nyp - 1, nzp - 1
    energies = np.ascontiguousarray(raw_energies[:-1, :-1, :-1, :], dtype=np.float64)
    k1_1d = np.linspace(0.0, 1.0, nx, endpoint=False, dtype=np.float64)
    k2_1d = np.linspace(0.0, 1.0, ny, endpoint=False, dtype=np.float64)
    k3_1d = np.linspace(0.0, 1.0, nz, endpoint=False, dtype=np.float64)

    ef_known = fermi_energy is not None
    ef = float(fermi_energy) if fermi_energy is not None else 0.0
    if not ef_known:
        log.warning("%s: no Fermi Energy found in BEGIN_INFO; defaulting to 0.0 eV.", file_path)

    result = Fermi3DResult(
        k1_1d=k1_1d,
        k2_1d=k2_1d,
        k3_1d=k3_1d,
        energies=energies,
        fermi_energy=ef,
        fermi_energy_known=ef_known,
        recip_vectors=recip_vectors,
        bxsf_origin=_origin,
    )
    log.info(
        "Loaded .bxsf summary: %d bands on periodic %dx%dx%d grid (general %dx%dx%d), "
        "E_F=%.6f eV [known=%s], E_range=[%.4f, %.4f] eV.",
        nbands,
        nx,
        ny,
        nz,
        nxp,
        nyp,
        nzp,
        ef,
        ef_known,
        float(np.min(energies)),
        float(np.max(energies)),
    )
    return result


def validate_bxsf_consistency(
    bxsf_result: Fermi3DResult,
    *,
    bxsf_path: str | Path | None = None,
    hr: HRData | None = None,
    wout: WoutData | None = None,
    expected_grid: tuple[int, int, int] | None = None,
    expected_fermi_energy: float | None = None,
    recip_tol: float = 1e-3,
    fermi_tol: float = 1e-4,
    eig_tol: float = 1e-3,
    logger: logging.Logger | None = None,
) -> None:
    """Validate a loaded ``.bxsf`` :class:`Fermi3DResult` against ``--nk``, ``.wout``, ``-f``, and ``--hr``.

    Checks:
        1. **Grid dimensions (``--nk``):** If ``expected_grid`` was explicitly supplied and
           differs from ``bxsf_result.grid``, raises :class:`Fermi3DError`.
        2. **Reciprocal lattice vectors:** If ``wout`` and ``bxsf_result.recip_vectors`` are
           both available and differ by more than ``recip_tol`` (**Å^-1**), raises
           :class:`Fermi3DError`.
        3. **Fermi energy:** If ``expected_fermi_energy`` (or ``wout.fermi_energy``) differs
           from ``bxsf_result.fermi_energy`` by more than ``fermi_tol`` (**eV**), logs a
           ``WARNING`` reporting both values (does not fail, as a shift may be intentional).
        4. **Origin eigenvalues (vs ``hr``):** Diagonalizes ``hr`` at the ``.bxsf`` origin
           k-point and compares raw eigenvalues (ignoring ``E_F``) against ``bxsf_result``
           at index ``(0, 0, 0)``. Raises :class:`Fermi3DError` on any eigenvalue discrepancy
           ``> eig_tol`` (or if ``.bxsf`` has more bands than ``hr.num_wann``). If ``.bxsf``
           has fewer bands than ``hr.num_wann`` and every stored band matches a unique
           eigenvalue of ``hr`` within ``eig_tol``, logs a ``WARNING`` noting that saving
           the ``.bxsf`` with ``--all-bands`` suppresses the warning at higher cost.
    """
    src = str(bxsf_path) if bxsf_path is not None else "<.bxsf>"

    # 1. Explicit --nk / grid consistency
    if expected_grid is not None and tuple(expected_grid) != bxsf_result.grid:
        raise Fermi3DError(
            f"Grid mismatch for {src}: requested --nk {tuple(expected_grid)}, "
            f"but .bxsf file has periodic grid {bxsf_result.grid}."
        )

    # 2. Reciprocal lattice vectors consistency
    if wout is not None and bxsf_result.recip_vectors is not None:
        if wout.lattice_vectors is not None:
            wout_recip = 2.0 * np.pi * np.linalg.inv(np.asarray(wout.lattice_vectors, dtype=np.float64)).T
        elif wout.reciprocal_vectors is not None:
            wout_recip = np.asarray(wout.reciprocal_vectors, dtype=np.float64)
        else:
            wout_recip = None
        if wout_recip is not None:
            recip_diff = float(np.max(np.abs(bxsf_result.recip_vectors - wout_recip)))
            if recip_diff > recip_tol:
                raise Fermi3DError(
                    f"Reciprocal lattice mismatch for {src}: max|B_bxsf - B_wout| = "
                    f"{recip_diff:.3e} Ang^-1 (> tol={recip_tol:.1e} Ang^-1).\n"
                    f"  .bxsf reciprocal vectors (Ang^-1):\n{bxsf_result.recip_vectors}\n"
                    f"  .wout reciprocal vectors (Ang^-1):\n{wout_recip}"
                )

    # 3. Fermi energy comparison (WARNING only, not an error)
    ref_ef: float | None = expected_fermi_energy
    ref_label = "provided input"
    if ref_ef is None and wout is not None and wout.fermi_energy is not None:
        ref_ef = float(wout.fermi_energy)
        ref_label = ".wout"
    if (
        ref_ef is not None
        and bxsf_result.fermi_energy_known
        and abs(float(ref_ef) - bxsf_result.fermi_energy) > fermi_tol
    ):
        if logger is not None:
            logger.warning(
                "Fermi energy discrepancy for %s: .bxsf has E_F = %.6f eV, while %s has "
                "E_F = %.6f eV (|diff| = %.3e eV). This may be intentional (e.g. a Fermi shift) "
                "or a mismatch between inputs.",
                src,
                bxsf_result.fermi_energy,
                ref_label,
                float(ref_ef),
                abs(float(ref_ef) - bxsf_result.fermi_energy),
            )

    # 4. Origin k-point eigenvalue check against _hr.dat
    if hr is not None:
        origin_cart = (
            np.asarray(bxsf_result.bxsf_origin, dtype=np.float64)
            if bxsf_result.bxsf_origin is not None
            else np.zeros(3, dtype=np.float64)
        )
        if np.allclose(origin_cart, 0.0, atol=1e-12):
            k_origin_frac = np.zeros((1, 3), dtype=np.float64)
        elif bxsf_result.recip_vectors is not None:
            k_origin_frac = (origin_cart @ np.linalg.inv(bxsf_result.recip_vectors)).reshape(1, 3)
        else:
            k_origin_frac = origin_cart.reshape(1, 3)

        e_hr = np.sort(solve_hr_kpoints(hr, k_origin_frac)[0][0])  # (num_wann,)
        e_bxsf = np.sort(bxsf_result.energies[0, 0, 0, :])  # (nb_bxsf,)
        nb_bxsf = int(e_bxsf.size)
        nw = int(hr.num_wann)

        if nb_bxsf > nw:
            raise Fermi3DError(
                f"Band count mismatch for {src}: .bxsf contains {nb_bxsf} bands, "
                f"which exceeds _hr.dat num_wann={nw}."
            )

        if nb_bxsf == nw:
            max_eig_diff = float(np.max(np.abs(e_bxsf - e_hr)))
            if max_eig_diff > eig_tol:
                raise Fermi3DError(
                    f"Eigenvalue mismatch at .bxsf origin k={np.round(k_origin_frac[0], 5).tolist()} "
                    f"for {src} vs _hr.dat: max|E_bxsf - E_hr| = {max_eig_diff:.3e} eV "
                    f"(> tol={eig_tol:.1e} eV). The .bxsf file and _hr.dat appear to belong "
                    "to different calculations."
                )
            if logger is not None:
                logger.info(
                    "Verified .bxsf consistency against _hr.dat at origin k=%s "
                    "(%d/%d bands matched, max|dE|=%.3e eV).",
                    np.round(k_origin_frac[0], 5).tolist(),
                    nb_bxsf,
                    nw,
                    max_eig_diff,
                )
        else:
            # 1-to-1 unmatched-closest matching preserves degeneracy multiplicities (e.g. Kramers doublets).
            used = np.zeros(nw, dtype=bool)
            max_eig_diff = 0.0
            for val in e_bxsf:
                avail = np.flatnonzero(~used)
                diffs = np.abs(e_hr[avail] - val)
                best_pos = int(np.argmin(diffs))
                best_diff = float(diffs[best_pos])
                used[avail[best_pos]] = True
                if best_diff > max_eig_diff:
                    max_eig_diff = best_diff

            if max_eig_diff > eig_tol:
                raise Fermi3DError(
                    f"Eigenvalue mismatch at .bxsf origin k={np.round(k_origin_frac[0], 5).tolist()} "
                    f"for {src} ({nb_bxsf} bands) vs _hr.dat ({nw} bands): "
                    f"max|E_bxsf - E_hr| = {max_eig_diff:.3e} eV (> tol={eig_tol:.1e} eV). "
                    "The .bxsf file and _hr.dat appear to belong to different calculations."
                )
            if logger is not None:
                logger.warning(
                    "Band count discrepancy for %s: .bxsf contains %d of %d _hr.dat bands "
                    "(origin eigenvalues agree within max|dE|=%.3e eV; non-crossing bands were "
                    "likely omitted). Exporting the .bxsf with --all-bands suppresses this "
                    "warning, though it is more expensive in file size and I/O.",
                    src,
                    nb_bxsf,
                    nw,
                    max_eig_diff,
                )


# ---------------------------------------------------------------------------
# Sparse Active-Voxel Refinement (Fermi3DShell) and .npz Save/Load
# ---------------------------------------------------------------------------


def _coarse_curvature_margin(energies: np.ndarray) -> np.ndarray:
    """Estimate per-voxel band-curvature sag bound :math:`\\frac{1}{8}\\sum_\\alpha |\\Delta^2_\\alpha E|` (eV).

    For a quadratic dispersion sampled on a periodic grid, the maximum interior
    deviation below/above linear interpolation across a voxel is bounded by
    :math:`\\frac{1}{8} \\sum_\\alpha h_\\alpha^2 |E_{\\alpha\\alpha}''|`.
    This vanishes for steep linear bands (avoiding wasted voxels) while peaking
    right at shallow pocket extrema and sharp avoided crossings.
    """
    nx, ny, nz, nb = energies.shape
    curv_pt = np.zeros((nx, ny, nz, nb), dtype=np.float64)
    if nx >= 3:
        d2x = np.abs(
            np.roll(energies, -1, axis=0) - 2.0 * energies + np.roll(energies, 1, axis=0)
        )
        curv_pt += d2x
    if ny >= 3:
        d2y = np.abs(
            np.roll(energies, -1, axis=1) - 2.0 * energies + np.roll(energies, 1, axis=1)
        )
        curv_pt += d2y
    if nz >= 3:
        d2z = np.abs(
            np.roll(energies, -1, axis=2) - 2.0 * energies + np.roll(energies, 1, axis=2)
        )
        curv_pt += d2z
    curv_pt *= 0.125

    c_pad = _pad_periodic_3d(curv_pt)
    curv_vox = np.zeros((nx, ny, nz, nb), dtype=np.float64)
    for dx, dy, dz in _CUBE_CORNER_OFFSETS:
        np.maximum(curv_vox, c_pad[dx : dx + nx, dy : dy + ny, dz : dz + nz, :], out=curv_vox)
    return curv_vox


def _sparse_curvature_margin(
    shell: Fermi3DShell,
    *,
    corner_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-voxel discrete curvature sag bound :math:`\\frac{1}{8}\\sum_\\alpha |\\Delta^2_\\alpha E|` on a sparse shell.

    Evaluates centered axial second differences at every active point whose ``±1``
    periodic neighbors along that axis are also present in ``shell.active_point_indices``
    (zero at outer boundary points where a neighbor is absent), then takes the max
    over each active voxel's 8 corners. Returns array of shape ``(N_vox, N_bands)``.
    """
    n_vox = shell.n_voxels_active
    n_pts = shell.n_points_active
    nb = int(shell.energies.shape[1])
    if n_vox == 0 or n_pts == 0 or nb == 0:
        return np.zeros((n_vox, nb), dtype=np.float64)

    fnx, fny, fnz = shell.fine_grid
    pts = shell.active_point_indices
    iz = pts % fnz
    rem = pts // fnz
    iy = rem % fny
    ix = rem // fny

    curv_pt = np.zeros((n_pts, nb), dtype=np.float64)

    def _accum_axis(plus_flat: np.ndarray, minus_flat: np.ndarray) -> None:
        pos_p = np.searchsorted(pts, plus_flat)
        in_p = pos_p < n_pts
        safe_p = np.where(in_p, pos_p, 0)
        ok_p = in_p & (pts[safe_p] == plus_flat)

        pos_m = np.searchsorted(pts, minus_flat)
        in_m = pos_m < n_pts
        safe_m = np.where(in_m, pos_m, 0)
        ok_m = in_m & (pts[safe_m] == minus_flat)

        both = ok_p & ok_m
        if np.any(both):
            idx = np.flatnonzero(both)
            curv_pt[idx] += np.abs(
                shell.energies[safe_p[idx]]
                - 2.0 * shell.energies[idx]
                + shell.energies[safe_m[idx]]
            )

    if fnx >= 3:
        _accum_axis(
            (((ix + 1) % fnx) * fny + iy) * fnz + iz,
            (((ix - 1) % fnx) * fny + iy) * fnz + iz,
        )
    if fny >= 3:
        _accum_axis(
            (ix * fny + ((iy + 1) % fny)) * fnz + iz,
            (ix * fny + ((iy - 1) % fny)) * fnz + iz,
        )
    if fnz >= 3:
        _accum_axis(
            (ix * fny + iy) * fnz + ((iz + 1) % fnz),
            (ix * fny + iy) * fnz + ((iz - 1) % fnz),
        )
    curv_pt *= 0.125

    if corner_pos is None:
        vox = shell.active_voxels
        cx = vox[:, 0 : 1] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 0]
        cy = vox[:, 1 : 2] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 1]
        cz = vox[:, 2 : 3] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 2]
        corner_flat = ((cx % fnx) * fny + (cy % fny)) * fnz + (cz % fnz)
        corner_pos = np.searchsorted(pts, corner_flat)

    return np.max(curv_pt[corner_pos], axis=1)


def _factor_int_primes(n: int) -> list[int]:
    """Return prime factors of ``n >= 1`` in ascending order (e.g. ``4 -> [2, 2]``, ``6 -> [2, 3]``)."""
    if n <= 1:
        return [1]
    factors: list[int] = []
    d = 2
    rem = int(n)
    while d * d <= rem:
        while rem % d == 0:
            factors.append(d)
            rem //= d
        d += 1 if d == 2 else 2
    if rem > 1:
        factors.append(rem)
    return factors


def _factor_refine_stages(sx: int, sy: int, sz: int) -> list[tuple[int, int, int]]:
    """Decompose ``(sx, sy, sz)`` into cascaded refinement stages.

    Examples:
        - ``(1, 1, 1) -> [(1, 1, 1)]``
        - ``(2, 2, 2) -> [(2, 2, 2)]``
        - ``(3, 3, 3) -> [(3, 3, 3)]``
        - ``(4, 4, 4) -> [(2, 2, 2), (2, 2, 2)]``
        - ``(6, 6, 6) -> [(2, 2, 2), (3, 3, 3)]``
        - ``(8, 8, 8) -> [(2, 2, 2), (2, 2, 2), (2, 2, 2)]``
        - ``(4, 4, 2) -> [(2, 2, 2), (2, 2, 1)]``
    """
    if sx == 1 and sy == 1 and sz == 1:
        return [(1, 1, 1)]
    fx = _factor_int_primes(sx)
    fy = _factor_int_primes(sy)
    fz = _factor_int_primes(sz)
    n_stages = max(len(fx), len(fy), len(fz))
    fx += [1] * (n_stages - len(fx))
    fy += [1] * (n_stages - len(fy))
    fz += [1] * (n_stages - len(fz))
    return [(fx[i], fy[i], fz[i]) for i in range(n_stages)]


def _prefilter_subvoxels_trilinear(
    parent_vox: np.ndarray,
    parent_corners_e: np.ndarray,
    parent_curv: np.ndarray,
    stage: tuple[int, int, int],
    *,
    fermi_energy: float,
    window: float,
    curv_safety: float = 2.0,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Pre-filter ``dsx * dsy * dsz`` fine sub-voxels inside each parent voxel via trilinear bounds.

    Used when a single stage has ``max(stage) >= 3`` (e.g. prime ``refine=3`` or ``5``)
    to skip fine sub-voxels that are provably far from ``fermi_energy`` given the
    8 parent corner energies plus ``curv_safety * parent_curv``.
    """
    dsx, dsy, dsz = stage
    n_pv = int(parent_vox.shape[0])
    if n_pv == 0:
        return np.empty((0, 3), dtype=np.int64)

    tx = np.linspace(0.0, 1.0, dsx + 1, dtype=np.float64)
    ty = np.linspace(0.0, 1.0, dsy + 1, dtype=np.float64)
    tz = np.linspace(0.0, 1.0, dsz + 1, dtype=np.float64)
    TX, TY, TZ = np.meshgrid(tx, ty, tz, indexing="ij")  # (dsx+1, dsy+1, dsz+1)

    w_sub = np.empty((dsx + 1, dsy + 1, dsz + 1, 8), dtype=np.float64)
    for c_idx, (ox, oy, oz) in enumerate(_CUBE_CORNER_OFFSETS):
        wx = TX if ox else (1.0 - TX)
        wy = TY if oy else (1.0 - TY)
        wz = TZ if oz else (1.0 - TZ)
        w_sub[..., c_idx] = wx * wy * wz

    sub_x, sub_y, sub_z = np.meshgrid(
        np.arange(dsx, dtype=np.int64),
        np.arange(dsy, dtype=np.int64),
        np.arange(dsz, dtype=np.int64),
        indexing="ij",
    )
    sub_offsets = np.column_stack([sub_x.ravel(), sub_y.ravel(), sub_z.ravel()])  # (S, 3)
    stage_vec = np.array([dsx, dsy, dsz], dtype=np.int64)
    ef = float(fermi_energy)

    kept_chunks: list[np.ndarray] = []
    for start in range(0, n_pv, chunk_size):
        stop = min(start + chunk_size, n_pv)
        ce = parent_corners_e[start:stop]  # (V, 8, nb)
        cv = parent_curv[start:stop]  # (V, nb)
        sub_e = np.einsum("ijkc,vcb->vijkb", w_sub, ce)

        s_min = np.full((stop - start, dsx, dsy, dsz, ce.shape[2]), np.inf, dtype=np.float64)
        s_max = np.full((stop - start, dsx, dsy, dsz, ce.shape[2]), -np.inf, dtype=np.float64)
        for ox, oy, oz in _CUBE_CORNER_OFFSETS:
            sl = sub_e[:, ox : ox + dsx, oy : oy + dsy, oz : oz + dsz, :]
            np.minimum(s_min, sl, out=s_min)
            np.maximum(s_max, sl, out=s_max)

        pad = float(window) + float(curv_safety) * cv[:, np.newaxis, np.newaxis, np.newaxis, :]
        keep_sub = np.any((s_min <= ef + pad) & (s_max >= ef - pad), axis=-1)  # (V, dsx, dsy, dsz)
        keep_flat = keep_sub.reshape(stop - start, -1)  # (V, S)
        v_idx, s_idx = np.nonzero(keep_flat)
        if v_idx.size > 0:
            vox_out = parent_vox[start + v_idx] * stage_vec + sub_offsets[s_idx]
            kept_chunks.append(vox_out)

    if not kept_chunks:
        return np.empty((0, 3), dtype=np.int64)
    return np.ascontiguousarray(np.concatenate(kept_chunks, axis=0), dtype=np.int64)


def refine_fermi3d_shell(
    coarse: Fermi3DResult,
    *,
    refine: int | Sequence[int],
    hr: HRData | None = None,
    wout: WoutData | None = None,
    spin_metadata: SpinMetadata | None = None,
    fermi_energy: float | None = None,
    shell_window: float | None = DEFAULT_SHELL_WINDOW,
    target_window: float = 0.0,
    trim: bool = True,
    wf_indices_0based: Sequence[int] | None = None,
    compute_velocity: bool = False,
    tr_symm: bool | None = None,
    use_sym: bool = True,
    verbosity: int = 0,
    logger: logging.Logger | None = None,
) -> Fermi3DShell:
    """Build a sparse fine-voxel :class:`Fermi3DShell` guided by a coarse :class:`Fermi3DResult`.

    Active-voxel selection:
        - When ``shell_window is None`` (**auto**, default): flags every coarse voxel
          whose 8 corners satisfy ``c_min <= E_F + target_window + curv_vox`` and
          ``c_max >= E_F - target_window - curv_vox``, where ``curv_vox`` is the local
          coarse-grid discrete curvature sag bound :math:`\\frac{1}{8}\\sum_\\alpha |\\Delta^2_\\alpha E|`.
          ``target_window`` defaults to ``0.0`` eV for ``fermi3D`` / geometric nesting
          and ``4.5 * sigma`` for Gaussian nesting.
        - When ``shell_window`` is an explicit non-negative float: honors that exact
          energy half-window (``c_min <= E_F + shell_window`` and ``c_max >= E_F - shell_window``)
          without overriding it with a coarse-span floor.

    Cascaded refinement & trimming:
        - Composite factors (e.g. ``refine=4 -> 2x2``, ``6 -> 2x3``, ``8 -> 2x2x2``)
          are refined hierarchically stage by stage, trimming intermediate shells with
          local sparse curvature protection between stages and computing optional
          ``--wf`` / ``--velocity`` only on the final stage.
        - Large prime stages (e.g. ``refine=3`` or ``5``) apply trilinear sub-voxel
          pre-filtering using parent corner energies plus ``2 * curvature`` before
          diagonalizing.
        - When ``trim=True`` (default) and ``refine > 1``, the final shell is trimmed
          via :meth:`Fermi3DShell.trim` to the exact target ``stored_window`` so unused
          fine voxels and k-points are pruned cleanly.
    """
    log = configure_logging(verbosity, logger=logger)
    sx, sy, sz = _normalize_refine_spec(refine)
    if sx < 1 or sy < 1 or sz < 1:
        raise Fermi3DError(f"refine_fermi3d_shell requires refine >= 1, got {(sx, sy, sz)}.")
    if shell_window is not None and shell_window < 0.0:
        raise Fermi3DError(f"shell_window must be >= 0.0 eV, got {shell_window}.")
    if target_window < 0.0:
        raise Fermi3DError(f"target_window must be >= 0.0 eV, got {target_window}.")

    t0 = time.perf_counter()
    nx, ny, nz = coarse.grid
    nbands = int(coarse.energies.shape[3])
    ef = coarse.fermi_energy if fermi_energy is None else float(fermi_energy)

    # Gather all 8 corners per coarse voxel to find active coarse voxels & active bands.
    e_pad = _pad_periodic_3d(coarse.energies)  # (nx+1, ny+1, nz+1, nbands)
    c_min = np.full((nx, ny, nz, nbands), np.inf, dtype=np.float64)
    c_max = np.full((nx, ny, nz, nbands), -np.inf, dtype=np.float64)
    for dx, dy, dz in _CUBE_CORNER_OFFSETS:
        sl = e_pad[dx : dx + nx, dy : dy + ny, dz : dz + nz, :]
        np.minimum(c_min, sl, out=c_min)
        np.maximum(c_max, sl, out=c_max)

    curv_vox_coarse = _coarse_curvature_margin(coarse.energies)
    if shell_window is None:
        eff_target = float(target_window)
        pad: np.ndarray | float = eff_target + curv_vox_coarse
        stored_window = eff_target
        med_curv = float(np.median(curv_vox_coarse)) if curv_vox_coarse.size else 0.0
        win_desc = f"auto(target={eff_target:.4f} + curv[med={med_curv:.4f}] eV)"
    else:
        stored_window = float(shell_window)
        pad = stored_window
        win_desc = f"{stored_window:.4f} eV"

    active_vb = (c_min <= ef + pad) & (c_max >= ef - pad)  # (nx, ny, nz, nbands)

    active_coarse_mask = np.any(active_vb, axis=3)  # (nx, ny, nz)
    active_band_mask = np.any(active_vb, axis=(0, 1, 2))  # (nbands,)

    active_coarse_vox = np.argwhere(active_coarse_mask).astype(np.int64)  # (N_cv, 3)
    band_indices = np.flatnonzero(active_band_mask).astype(np.int64)

    fine_grid = (nx * sx, ny * sy, nz * sz)
    fnx, fny, fnz = fine_grid

    # Extract system fingerprint metadata for .npz consistency checks.
    lattice_vectors: np.ndarray | None = None
    recip_vectors: np.ndarray | None = None
    atom_symbols: tuple[str, ...] = ()
    atom_frac_coords: np.ndarray | None = None
    if wout is not None and wout.lattice_vectors is not None:
        lattice_vectors = np.asarray(wout.lattice_vectors, dtype=np.float64)
        recip_vectors = 2.0 * np.pi * np.linalg.inv(lattice_vectors).T
    elif coarse.recip_vectors is not None:
        recip_vectors = np.asarray(coarse.recip_vectors, dtype=np.float64)
        lattice_vectors = 2.0 * np.pi * np.linalg.inv(recip_vectors).T
    if wout is not None and wout.atoms:
        atom_symbols = tuple(a.symbol for a in wout.atoms)
        atom_frac_coords = np.asarray([a.frac_coords for a in wout.atoms], dtype=np.float64)

    spinors_flag: bool | None = None
    if spin_metadata is not None:
        spinors_flag = bool(spin_metadata.spinors)
    elif hr is not None:
        spinors_flag = bool(hr.spinors)
    elif wout is not None:
        spinors_flag = wout.spinors

    num_wann = hr.num_wann if hr is not None else (
        wout.num_wann if (wout is not None and wout.num_wann is not None) else nbands
    )
    wf_0b_tuple = tuple(int(i) for i in wf_indices_0based) if wf_indices_0based is not None else None

    if active_coarse_vox.shape[0] == 0 or band_indices.size == 0:
        log.warning(
            "No active voxels found around E_F=%.4f eV (shell_window=%s); "
            "returning empty Fermi3DShell.",
            ef,
            win_desc,
        )
        return Fermi3DShell(
            coarse_grid=(nx, ny, nz),
            refine=(sx, sy, sz),
            fine_grid=fine_grid,
            fermi_energy=ef,
            shell_window=stored_window,
            band_indices=band_indices,
            num_wann=num_wann,
            active_voxels=np.empty((0, 3), dtype=np.int64),
            active_point_indices=np.empty((0,), dtype=np.int64),
            energies=np.empty((0, band_indices.size), dtype=np.float64),
            weights=(
                np.empty((0, band_indices.size), dtype=np.float64)
                if wf_0b_tuple is not None
                else None
            ),
            wf_indices_0based=wf_0b_tuple,
            fermi_velocity=(
                np.empty((0, band_indices.size), dtype=np.float64)
                if compute_velocity
                else None
            ),
            lattice_vectors=lattice_vectors,
            recip_vectors=recip_vectors,
            atom_symbols=atom_symbols,
            atom_frac_coords=atom_frac_coords,
            spinors=spinors_flag,
            source_hr=str(hr.source) if (hr is not None and hr.source is not None) else None,
            source_wout=str(wout.source) if (wout is not None and wout.source is not None) else None,
        )

    # Build initial refine=(1, 1, 1) shell directly from coarse energies (zero extra diag).
    cx0 = active_coarse_vox[:, 0 : 1] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 0]
    cy0 = active_coarse_vox[:, 1 : 2] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 1]
    cz0 = active_coarse_vox[:, 2 : 3] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 2]
    corner_flat0 = ((cx0 % nx) * ny + (cy0 % ny)) * nz + (cz0 % nz)
    pts0 = np.unique(corner_flat0.ravel()).astype(np.int64)

    e_flat0 = coarse.energies.reshape(-1, nbands)
    e_shell0 = np.ascontiguousarray(e_flat0[pts0][:, band_indices], dtype=np.float64)
    w_shell0: np.ndarray | None = None
    v_shell0: np.ndarray | None = None
    if (sx, sy, sz) == (1, 1, 1):
        if wf_0b_tuple is not None and coarse.weights is not None:
            w_flat = coarse.weights.reshape(-1, nbands)
            w_shell0 = np.ascontiguousarray(w_flat[pts0][:, band_indices], dtype=np.float64)
        if compute_velocity and coarse.fermi_velocity is not None:
            v_flat = coarse.fermi_velocity.reshape(-1, nbands)
            v_shell0 = np.ascontiguousarray(v_flat[pts0][:, band_indices], dtype=np.float64)

    current = Fermi3DShell(
        coarse_grid=(nx, ny, nz),
        refine=(1, 1, 1),
        fine_grid=(nx, ny, nz),
        fermi_energy=ef,
        shell_window=stored_window,
        band_indices=band_indices,
        num_wann=num_wann,
        active_voxels=active_coarse_vox,
        active_point_indices=pts0,
        energies=e_shell0,
        weights=w_shell0,
        wf_indices_0based=wf_0b_tuple if w_shell0 is not None else None,
        fermi_velocity=v_shell0,
        lattice_vectors=lattice_vectors,
        recip_vectors=recip_vectors,
        atom_symbols=atom_symbols,
        atom_frac_coords=atom_frac_coords,
        spinors=spinors_flag,
        source_hr=str(hr.source) if (hr is not None and hr.source is not None) else None,
        source_wout=str(wout.source) if (wout is not None and wout.source is not None) else None,
    )

    if (sx, sy, sz) == (1, 1, 1):
        elapsed = time.perf_counter() - t0
        log.info(
            "Built sparse Fermi3DShell: coarse %dx%dx%d x refine 1x1x1 -> effective %dx%dx%d "
            "(%d/%d active voxels = %.1f%%, %d unique fine pts, 0 IBZ evals, %d/%d active bands, "
            "E_F=%.4f eV, shell_window=%s) in %.3f s.",
            nx,
            ny,
            nz,
            nx,
            ny,
            nz,
            current.n_voxels_active,
            current.n_voxels_total,
            100.0 * current.active_fraction,
            current.n_points_active,
            current.band_indices.size,
            num_wann,
            ef,
            win_desc,
            elapsed,
        )
        return current

    if hr is None:
        raise Fermi3DError(
            f"Refining with factor {(sx, sy, sz)} requires a tight-binding Hamiltonian (--hr)."
        )
    if compute_velocity and lattice_vectors is None:
        raise Fermi3DError(
            "Lattice vectors (.wout) are required for --velocity on refined shells."
        )

    # Instantiate Symmetry once and reuse across all cascaded refinement stages.
    sym = Symmetry(
        hr,
        wout=wout,
        tr_symm=tr_symm,
        use_sym=use_sym,
        verbosity=verbosity,
        logger=log,
    )
    eff_tr_final: bool | None = None
    eff_sym_final: bool | None = None
    if wf_0b_tuple is not None:
        # Crystal ops mix Wannier orbitals; skip crystal ops on the final stage when computing --wf.
        eff_sym_final = False
        if sym.use_tr and sym.tr_info is not None and not sym.tr_info.has_tr_basis:
            log.warning(
                "Skipping TRS on refined shell for --wf because the Wannier basis is not T-covariant."
            )
            eff_tr_final = False

    stages = _factor_refine_stages(sx, sy, sz)
    total_ibz_evals = 0
    cum_rx, cum_ry, cum_rz = 1, 1, 1
    bands_are_global = nbands == hr.num_wann

    for st_idx, (dsx, dsy, dsz) in enumerate(stages):
        is_last = st_idx == len(stages) - 1
        pnx, pny, pnz = current.fine_grid
        snx, sny, snz = pnx * dsx, pny * dsy, pnz * dsz
        cum_rx *= dsx
        cum_ry *= dsy
        cum_rz *= dsz

        if current.n_voxels_active == 0 or current.band_indices.size == 0:
            current = Fermi3DShell(
                coarse_grid=(nx, ny, nz),
                refine=(cum_rx, cum_ry, cum_rz),
                fine_grid=(snx, sny, snz),
                fermi_energy=ef,
                shell_window=stored_window,
                band_indices=current.band_indices,
                num_wann=num_wann,
                active_voxels=np.empty((0, 3), dtype=np.int64),
                active_point_indices=np.empty((0,), dtype=np.int64),
                energies=np.empty((0, current.band_indices.size), dtype=np.float64),
                weights=(
                    np.empty((0, current.band_indices.size), dtype=np.float64)
                    if (is_last and wf_0b_tuple is not None)
                    else None
                ),
                wf_indices_0based=wf_0b_tuple if is_last else None,
                fermi_velocity=(
                    np.empty((0, current.band_indices.size), dtype=np.float64)
                    if (is_last and compute_velocity)
                    else None
                ),
                lattice_vectors=lattice_vectors,
                recip_vectors=recip_vectors,
                atom_symbols=atom_symbols,
                atom_frac_coords=atom_frac_coords,
                spinors=spinors_flag,
                source_hr=current.source_hr,
                source_wout=current.source_wout,
            )
            continue

        # Subdivide active parent voxels into (dsx, dsy, dsz) child voxels.
        # For stages with max(stage) >= 3 (e.g. prime refine=3 or 5), pre-filter sub-voxels
        # using trilinear parent corner bounds + 2*curvature to avoid O(S^3) waste.
        if max(dsx, dsy, dsz) >= 3:
            pv = current.active_voxels
            pcx = pv[:, 0 : 1] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 0]
            pcy = pv[:, 1 : 2] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 1]
            pcz = pv[:, 2 : 3] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 2]
            p_flat = ((pcx % pnx) * pny + (pcy % pny)) * pnz + (pcz % pnz)
            p_pos = np.searchsorted(current.active_point_indices, p_flat)
            p_corners_e = current.energies[p_pos]  # (N_pv, 8, nb_cur)
            if st_idx == 0:
                p_curv = curv_vox_coarse[pv[:, 0], pv[:, 1], pv[:, 2]][:, band_indices]
            else:
                p_curv = _sparse_curvature_margin(current, corner_pos=p_pos)
            child_vox = _prefilter_subvoxels_trilinear(
                pv,
                p_corners_e,
                p_curv,
                (dsx, dsy, dsz),
                fermi_energy=ef,
                window=stored_window,
            )
        else:
            sub_x, sub_y, sub_z = np.meshgrid(
                np.arange(dsx, dtype=np.int64),
                np.arange(dsy, dtype=np.int64),
                np.arange(dsz, dtype=np.int64),
                indexing="ij",
            )
            sub_offsets = np.column_stack([sub_x.ravel(), sub_y.ravel(), sub_z.ravel()])
            child_vox = (
                current.active_voxels[:, np.newaxis, :]
                * np.array([dsx, dsy, dsz], dtype=np.int64)
                + sub_offsets[np.newaxis, :, :]
            ).reshape(-1, 3)

        if child_vox.shape[0] == 0:
            current = Fermi3DShell(
                coarse_grid=(nx, ny, nz),
                refine=(cum_rx, cum_ry, cum_rz),
                fine_grid=(snx, sny, snz),
                fermi_energy=ef,
                shell_window=stored_window,
                band_indices=current.band_indices,
                num_wann=num_wann,
                active_voxels=np.empty((0, 3), dtype=np.int64),
                active_point_indices=np.empty((0,), dtype=np.int64),
                energies=np.empty((0, current.band_indices.size), dtype=np.float64),
                weights=(
                    np.empty((0, current.band_indices.size), dtype=np.float64)
                    if (is_last and wf_0b_tuple is not None)
                    else None
                ),
                wf_indices_0based=wf_0b_tuple if is_last else None,
                fermi_velocity=(
                    np.empty((0, current.band_indices.size), dtype=np.float64)
                    if (is_last and compute_velocity)
                    else None
                ),
                lattice_vectors=lattice_vectors,
                recip_vectors=recip_vectors,
                atom_symbols=atom_symbols,
                atom_frac_coords=atom_frac_coords,
                spinors=spinors_flag,
                source_hr=current.source_hr,
                source_wout=current.source_wout,
            )
            continue

        cx = child_vox[:, 0 : 1] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 0]
        cy = child_vox[:, 1 : 2] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 1]
        cz = child_vox[:, 2 : 3] + _CUBE_CORNER_OFFSETS[np.newaxis, :, 2]
        corner_flat = ((cx % snx) * sny + (cy % sny)) * snz + (cz % snz)
        child_pts = np.unique(corner_flat.ravel()).astype(np.int64)

        f_iz = child_pts % snz
        rem = child_pts // snz
        f_iy = rem % sny
        f_ix = rem // sny
        k_active_frac = np.column_stack(
            [f_ix / float(snx), f_iy / float(sny), f_iz / float(snz)]
        )

        # Intermediate stages only need eigenvalues, so full crystal + TRS symmetry always applies!
        stage_tr = eff_tr_final if is_last else None
        stage_sym = eff_sym_final if is_last else None
        k_ibz_frac = sym.reduce_points(
            k_active_frac,
            apply_tr=stage_tr,
            apply_sym=stage_sym,
            grid=(snx, sny, snz),
        )
        n_ibz_stage = int(k_ibz_frac.shape[0])
        total_ibz_evals += n_ibz_stage

        weights_stage: np.ndarray | None = None
        vel_stage: np.ndarray | None = None
        cur_bands = current.band_indices

        if is_last and compute_velocity:
            assert lattice_vectors is not None
            e_ibz, v_ibz, _ = solve_hr_bands_and_velocity(
                hr, k_ibz_frac, lattice_vectors, keep_eigenvectors=False
            )
            if not bands_are_global:
                e_min_b = np.min(e_ibz, axis=0)
                e_max_b = np.max(e_ibz, axis=0)
                cur_bands = np.flatnonzero(
                    (e_min_b <= ef + stored_window) & (e_max_b >= ef - stored_window)
                ).astype(np.int64)
                bands_are_global = True
            energies_stage = np.ascontiguousarray(
                sym.unpack_points(e_ibz[:, cur_bands]), dtype=np.float64
            )
            vel_stage = np.ascontiguousarray(
                sym.unpack_points(v_ibz[:, cur_bands]), dtype=np.float64
            )
        else:
            stage_wf = wf_0b_tuple if is_last else None
            e_ibz, w_ibz, _ = solve_hr_kpoints(
                hr,
                k_ibz_frac,
                wf_indices_0based=stage_wf,
                keep_eigenvectors=False,
            )
            if not bands_are_global:
                e_min_b = np.min(e_ibz, axis=0)
                e_max_b = np.max(e_ibz, axis=0)
                cur_bands = np.flatnonzero(
                    (e_min_b <= ef + stored_window) & (e_max_b >= ef - stored_window)
                ).astype(np.int64)
                bands_are_global = True
            energies_stage = np.ascontiguousarray(
                sym.unpack_points(e_ibz[:, cur_bands]), dtype=np.float64
            )
            if w_ibz is not None:
                weights_stage = np.ascontiguousarray(
                    sym.unpack_points(w_ibz[:, cur_bands]), dtype=np.float64
                )

        current = Fermi3DShell(
            coarse_grid=(nx, ny, nz),
            refine=(cum_rx, cum_ry, cum_rz),
            fine_grid=(snx, sny, snz),
            fermi_energy=ef,
            shell_window=stored_window,
            band_indices=cur_bands,
            num_wann=num_wann,
            active_voxels=child_vox,
            active_point_indices=child_pts,
            energies=energies_stage,
            weights=weights_stage,
            wf_indices_0based=wf_0b_tuple if weights_stage is not None else None,
            fermi_velocity=vel_stage,
            lattice_vectors=lattice_vectors,
            recip_vectors=recip_vectors,
            atom_symbols=atom_symbols,
            atom_frac_coords=atom_frac_coords,
            spinors=spinors_flag,
            source_hr=current.source_hr,
            source_wout=current.source_wout,
        )

        # Between cascaded stages: trim using real diagonalized energies + local curvature margin.
        # After the final stage (if trim=True): trim cleanly to exact stored_window.
        if not is_last:
            pre_vox = current.n_voxels_active
            current = current.trim(
                window=stored_window,
                fermi_energy=ef,
                include_curvature=(shell_window is None),
            )
            log.info(
                "Cascaded refine stage %d/%d (%dx%dx%d -> %dx%dx%d): %d IBZ evals; "
                "trimmed %d -> %d voxels (%.1f%% of %dx%dx%d).",
                st_idx + 1,
                len(stages),
                pnx,
                pny,
                pnz,
                snx,
                sny,
                snz,
                n_ibz_stage,
                pre_vox,
                current.n_voxels_active,
                100.0 * current.active_fraction,
                snx,
                sny,
                snz,
            )
        elif trim:
            pre_vox = current.n_voxels_active
            current = current.trim(
                window=stored_window,
                fermi_energy=ef,
                include_curvature=False,
            )
            if pre_vox != current.n_voxels_active:
                log.debug(
                    "Post-refinement trim: %d -> %d fine voxels (%.1f%% -> %.1f%%), %d unique pts.",
                    pre_vox,
                    current.n_voxels_active,
                    100.0 * float(pre_vox) / float(current.n_voxels_total),
                    100.0 * current.active_fraction,
                    current.n_points_active,
                )

    elapsed = time.perf_counter() - t0
    stage_desc = " -> ".join(f"{a}x{b}x{c}" for a, b, c in stages)
    log.info(
        "Built sparse Fermi3DShell: coarse %dx%dx%d x refine %dx%dx%d [%s] -> effective %dx%dx%d "
        "(%d/%d active voxels = %.1f%%, %d unique fine pts, %d total IBZ evals, %d/%d active bands, "
        "E_F=%.4f eV, shell_window=%s) in %.3f s.",
        nx,
        ny,
        nz,
        sx,
        sy,
        sz,
        stage_desc,
        fnx,
        fny,
        fnz,
        current.n_voxels_active,
        current.n_voxels_total,
        100.0 * current.active_fraction,
        current.n_points_active,
        total_ibz_evals,
        current.band_indices.size,
        num_wann,
        ef,
        win_desc,
        elapsed,
    )
    return current


def save_fermi3d_shell(
    path: str | Path,
    shell: Fermi3DShell,
    *,
    logger: logging.Logger | None = None,
) -> Path:
    """Save a sparse :class:`Fermi3DShell` (including system consistency metadata) to ``.npz``."""
    out_path = Path(path)
    if out_path.suffix.lower() != ".npz":
        out_path = out_path.with_suffix(out_path.suffix + ".npz")
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "format_version": np.array(SHELL_FORMAT_VERSION, dtype=np.int64),
        "coarse_grid": np.asarray(shell.coarse_grid, dtype=np.int64),
        "refine": np.asarray(shell.refine, dtype=np.int64),
        "fine_grid": np.asarray(shell.fine_grid, dtype=np.int64),
        "fermi_energy": np.array(float(shell.fermi_energy), dtype=np.float64),
        "shell_window": np.array(float(shell.shell_window), dtype=np.float64),
        "band_indices": np.asarray(shell.band_indices, dtype=np.int64),
        "num_wann": np.array(int(shell.num_wann), dtype=np.int64),
        "active_voxels": np.asarray(shell.active_voxels, dtype=np.int64),
        "active_point_indices": np.asarray(shell.active_point_indices, dtype=np.int64),
        "energies": np.asarray(shell.energies, dtype=np.float64),
        "has_weights": np.array(shell.weights is not None, dtype=bool),
        "has_fermi_velocity": np.array(shell.fermi_velocity is not None, dtype=bool),
        "has_lattice_vectors": np.array(shell.lattice_vectors is not None, dtype=bool),
        "has_recip_vectors": np.array(shell.recip_vectors is not None, dtype=bool),
        "has_atoms": np.array(
            bool(shell.atom_symbols) and shell.atom_frac_coords is not None, dtype=bool
        ),
        "spinors_state": np.array(
            -1 if shell.spinors is None else (1 if shell.spinors else 0), dtype=np.int8
        ),
        "source_hr": np.array(shell.source_hr or "", dtype=str),
        "source_wout": np.array(shell.source_wout or "", dtype=str),
    }
    if shell.weights is not None:
        payload["weights"] = np.asarray(shell.weights, dtype=np.float64)
        payload["wf_indices_0based"] = np.asarray(
            shell.wf_indices_0based if shell.wf_indices_0based is not None else (),
            dtype=np.int64,
        )
    if shell.fermi_velocity is not None:
        payload["fermi_velocity"] = np.asarray(shell.fermi_velocity, dtype=np.float64)
    if shell.lattice_vectors is not None:
        payload["lattice_vectors"] = np.asarray(shell.lattice_vectors, dtype=np.float64)
    if shell.recip_vectors is not None:
        payload["recip_vectors"] = np.asarray(shell.recip_vectors, dtype=np.float64)
    if shell.atom_symbols and shell.atom_frac_coords is not None:
        payload["atom_symbols"] = np.asarray(shell.atom_symbols, dtype=str)
        payload["atom_frac_coords"] = np.asarray(shell.atom_frac_coords, dtype=np.float64)

    np.savez_compressed(out_path, **payload)
    if logger is not None:
        size_kb = out_path.stat().st_size / 1024.0
        logger.info(
            "Saved sparse Fermi3DShell to %s (%.1f KB; effective %dx%dx%d, %d active voxels, E_F=%.6f eV).",
            out_path,
            size_kb,
            *shell.fine_grid,
            shell.n_voxels_active,
            shell.fermi_energy,
        )
    return out_path


def load_fermi3d_shell(
    path: str | Path,
    *,
    fermi_energy: float | None,
    fermi_tol: float = DEFAULT_SHELL_FERMI_TOL,
    wout: WoutData | None = None,
    hr: HRData | None = None,
    spin_metadata: SpinMetadata | None = None,
    lattice_tol: float = 1e-4,
    atom_tol: float = 1e-3,
    verbosity: int = 0,
    logger: logging.Logger | None = None,
) -> Fermi3DShell:
    """Load a sparse :class:`Fermi3DShell` from ``.npz`` with strict Fermi-energy and system checks.

    Args:
        path: Input ``.npz`` file path created by :func:`save_fermi3d_shell`.
        fermi_energy: **Required** Fermi energy in **eV**; raises :class:`Fermi3DError`
            if omitted (``None``) or if it differs from the stored Fermi energy by more
            than ``fermi_tol``.
        fermi_tol: Allowed absolute difference in **eV** between requested and stored ``fermi_energy``.
        wout: Optional :class:`WoutData` for verifying lattice vectors, atomic structure,
            and ``num_wann`` against the stored system fingerprint.
        hr: Optional :class:`HRData` for verifying ``num_wann`` and ``spinors``.
        spin_metadata: Optional :class:`SpinMetadata` for verifying ``spinors``.

    Raises:
        Fermi3DError: If ``fermi_energy`` is missing/mismatched, the file is invalid,
            or any physical system fingerprint differs.
    """
    log = configure_logging(verbosity, logger=logger)
    file_path = Path(path)
    if not file_path.is_file():
        raise Fermi3DError(f"Refined Fermi-surface .npz file not found: {file_path}")

    if fermi_energy is None or not np.isfinite(float(fermi_energy)):
        raise Fermi3DError(
            f"Loading {file_path} requires an explicit Fermi energy (-f / fermi_energy) "
            "to verify consistency with the stored Fermi3DShell."
        )
    req_ef = float(fermi_energy)

    try:
        data = np.load(file_path, allow_pickle=False)
    except Exception as exc:
        raise Fermi3DError(f"Failed to load .npz shell {file_path}: {exc}") from exc

    with data:
        required_keys = (
            "format_version",
            "coarse_grid",
            "refine",
            "fine_grid",
            "fermi_energy",
            "shell_window",
            "band_indices",
            "num_wann",
            "active_voxels",
            "active_point_indices",
            "energies",
        )
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise Fermi3DError(
                f"{file_path}: not a valid qm-wannier Fermi3DShell .npz (missing keys: {missing})."
            )

        version = int(data["format_version"])
        if version != SHELL_FORMAT_VERSION:
            raise Fermi3DError(
                f"{file_path}: unsupported Fermi3DShell format_version={version} "
                f"(expected {SHELL_FORMAT_VERSION})."
            )

        stored_ef = float(data["fermi_energy"])
        ef_diff = abs(req_ef - stored_ef)
        if ef_diff > fermi_tol:
            raise Fermi3DError(
                f"Fermi energy mismatch when loading {file_path}: requested E_F={req_ef:.6f} eV, "
                f"but stored .npz shell was computed at E_F={stored_ef:.6f} eV "
                f"(|diff|={ef_diff:.3e} eV > tol={fermi_tol:.1e} eV)."
            )

        coarse_grid = tuple(int(v) for v in data["coarse_grid"].tolist())
        refine_tuple = tuple(int(v) for v in data["refine"].tolist())
        fine_grid = tuple(int(v) for v in data["fine_grid"].tolist())
        if len(coarse_grid) != 3 or len(refine_tuple) != 3 or len(fine_grid) != 3:
            raise Fermi3DError(f"{file_path}: malformed grid metadata in .npz shell.")
        expected_fine = (
            coarse_grid[0] * refine_tuple[0],
            coarse_grid[1] * refine_tuple[1],
            coarse_grid[2] * refine_tuple[2],
        )
        if fine_grid != expected_fine:
            raise Fermi3DError(
                f"{file_path}: inconsistent fine_grid={fine_grid} vs coarse_grid*refine={expected_fine}."
            )

        shell_window = float(data["shell_window"])
        band_indices = np.asarray(data["band_indices"], dtype=np.int64)
        num_wann = int(data["num_wann"])
        active_voxels = np.asarray(data["active_voxels"], dtype=np.int64)
        active_point_indices = np.asarray(data["active_point_indices"], dtype=np.int64)
        energies = np.asarray(data["energies"], dtype=np.float64)

        if energies.shape != (active_point_indices.size, band_indices.size):
            raise Fermi3DError(
                f"{file_path}: energies shape {energies.shape} does not match "
                f"({active_point_indices.size}, {band_indices.size})."
            )
        if not np.all(np.isfinite(energies)):
            raise Fermi3DError(f"{file_path}: non-finite values detected in stored energies.")
        n_fine_total = fine_grid[0] * fine_grid[1] * fine_grid[2]
        if active_point_indices.size > 0 and (
            int(active_point_indices[0]) < 0 or int(active_point_indices[-1]) >= n_fine_total
        ):
            raise Fermi3DError(f"{file_path}: active_point_indices out of bounds for {fine_grid}.")

        weights = (
            np.asarray(data["weights"], dtype=np.float64)
            if bool(data.get("has_weights", False)) and "weights" in data
            else None
        )
        wf_0b = (
            tuple(int(i) for i in data["wf_indices_0based"].tolist())
            if weights is not None and "wf_indices_0based" in data
            else None
        )
        fermi_velocity = (
            np.asarray(data["fermi_velocity"], dtype=np.float64)
            if bool(data.get("has_fermi_velocity", False)) and "fermi_velocity" in data
            else None
        )
        lattice_vectors = (
            np.asarray(data["lattice_vectors"], dtype=np.float64)
            if bool(data.get("has_lattice_vectors", False)) and "lattice_vectors" in data
            else None
        )
        recip_vectors = (
            np.asarray(data["recip_vectors"], dtype=np.float64)
            if bool(data.get("has_recip_vectors", False)) and "recip_vectors" in data
            else None
        )
        atom_symbols: tuple[str, ...] = ()
        atom_frac_coords: np.ndarray | None = None
        if bool(data.get("has_atoms", False)) and "atom_symbols" in data and "atom_frac_coords" in data:
            atom_symbols = tuple(str(s) for s in data["atom_symbols"].tolist())
            atom_frac_coords = np.asarray(data["atom_frac_coords"], dtype=np.float64)

        spin_state = int(data["spinors_state"]) if "spinors_state" in data else -1
        stored_spinors: bool | None = None if spin_state < 0 else bool(spin_state)
        source_hr = str(data["source_hr"]) if "source_hr" in data else ""
        source_wout = str(data["source_wout"]) if "source_wout" in data else ""

    # System consistency checks against current wout / hr / spin_metadata!
    if wout is not None:
        if wout.num_wann is not None and wout.num_wann != num_wann:
            raise Fermi3DError(
                f"System mismatch loading {file_path}: .wout has num_wann={wout.num_wann}, "
                f"but .npz shell was computed for num_wann={num_wann}."
            )
        if wout.lattice_vectors is not None and lattice_vectors is not None:
            lat_diff = float(np.max(np.abs(np.asarray(wout.lattice_vectors) - lattice_vectors)))
            if lat_diff > lattice_tol:
                raise Fermi3DError(
                    f"Crystal lattice mismatch loading {file_path}: max|A_wout - A_npz|="
                    f"{lat_diff:.3e} Ang (> tol={lattice_tol:.1e} Ang). Are these the same system?"
                )
        if wout.atoms and atom_symbols and atom_frac_coords is not None:
            wout_syms = tuple(a.symbol for a in wout.atoms)
            if wout_syms != atom_symbols:
                raise Fermi3DError(
                    f"Atomic species mismatch loading {file_path}: .wout has {wout_syms}, "
                    f"but .npz shell has {atom_symbols}."
                )
            wout_frac = np.asarray([a.frac_coords for a in wout.atoms], dtype=np.float64)
            delta = wout_frac - atom_frac_coords
            delta -= np.rint(delta)
            atom_diff = float(np.max(np.abs(delta)))
            if atom_diff > atom_tol:
                raise Fermi3DError(
                    f"Atomic positions mismatch loading {file_path}: max fractional shift "
                    f"{atom_diff:.3e} (> tol={atom_tol:.1e}). Are these the same system?"
                )

    if hr is not None:
        if hr.num_wann != num_wann:
            raise Fermi3DError(
                f"System mismatch loading {file_path}: _hr.dat has num_wann={hr.num_wann}, "
                f"but .npz shell was computed for num_wann={num_wann}."
            )
        if stored_spinors is not None and bool(hr.spinors) != stored_spinors:
            raise Fermi3DError(
                f"Spinor mismatch loading {file_path}: _hr.dat has spinors={hr.spinors}, "
                f"but .npz shell has spinors={stored_spinors}."
            )

    if spin_metadata is not None and stored_spinors is not None:
        if bool(spin_metadata.spinors) != stored_spinors:
            raise Fermi3DError(
                f"Spinor/SOC mismatch loading {file_path}: current inputs resolved "
                f"spinors={spin_metadata.spinors}, but .npz shell has spinors={stored_spinors}."
            )

    shell = Fermi3DShell(
        coarse_grid=coarse_grid,  # type: ignore[arg-type]
        refine=refine_tuple,  # type: ignore[arg-type]
        fine_grid=fine_grid,  # type: ignore[arg-type]
        fermi_energy=stored_ef,
        shell_window=shell_window,
        band_indices=band_indices,
        num_wann=num_wann,
        active_voxels=active_voxels,
        active_point_indices=active_point_indices,
        energies=energies,
        weights=weights,
        wf_indices_0based=wf_0b,
        fermi_velocity=fermi_velocity,
        lattice_vectors=lattice_vectors,
        recip_vectors=recip_vectors,
        atom_symbols=atom_symbols,
        atom_frac_coords=atom_frac_coords,
        spinors=stored_spinors,
        source_hr=source_hr or None,
        source_wout=source_wout or None,
    )
    log.info(
        "Loaded sparse Fermi3DShell from %s: effective %dx%dx%d (coarse %dx%dx%d x %dx%dx%d), "
        "%d active voxels (%.1f%%), %d active bands, E_F=%.6f eV (verified).",
        file_path,
        *shell.fine_grid,
        *shell.coarse_grid,
        *shell.refine,
        shell.n_voxels_active,
        100.0 * shell.active_fraction,
        shell.band_indices.size,
        shell.fermi_energy,
    )
    return shell


# ---------------------------------------------------------------------------
# Calculator, Plotter, and Stateful Workflow
# ---------------------------------------------------------------------------


class Fermi3DCalculator:
    """Exact 3D tight-binding band calculator on a uniform periodic fractional mesh."""

    def __init__(
        self,
        hr: HRData,
        config: Fermi3DConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.hr = hr
        self.config = config
        self.wout = wout if wout is not None else config.wout
        self.logger = configure_logging(config.verbosity, logger=logger)

    def run(self, *, keep_eigenvectors: bool = False) -> Fermi3DResult:
        """Diagonalize :math:`H(\\mathbf{k})` across the full 3D periodic mesh."""
        t0 = time.perf_counter()
        nx, ny, nz = self.config.grid
        n_k = nx * ny * nz

        wf_0based = self.config.wf_indices_0based
        wf_1based = self.config.wf_indices_1based
        if wf_1based is not None and wf_1based[-1] > self.hr.num_wann:
            raise Fermi3DError(
                f"Wannier function index {wf_1based[-1]} exceeds num_wann={self.hr.num_wann} "
                f"(valid 1-based range: 1..{self.hr.num_wann})."
            )
        if wf_1based is not None and wf_0based is not None and self.config.verbosity >= 0:
            print(
                f"Wannier functions (1-based -> 0-based Python): "
                f"{list(wf_1based)} -> {list(wf_0based)}"
            )

        vel_cell: np.ndarray | None = None
        if self.config.fermi_velocity:
            vel_cell = _extract_lattice_vectors(
                self.wout, purpose="Fermi-velocity (--velocity) calculation"
            )

        log_result_memory_estimate(
            "fermi3D",
            n_k=n_k,
            num_wann=self.hr.num_wann,
            keep_eigenvectors=keep_eigenvectors,
            has_weights=(wf_0based is not None),
            has_velocity=self.config.fermi_velocity,
            logger=self.logger,
        )

        # Reduce the periodic 3D grid via Symmetry (auto-detects TRS + spglib crystal ops).
        sym = Symmetry(
            self.hr,
            wout=self.wout,
            tr_symm=self.config.tr_symm,
            use_sym=self.config.use_sym,
            verbosity=self.config.verbosity,
            logger=self.logger,
        )
        k_ibz_frac = sym.reduce_grid(
            self.config.grid,
            need_weights=(wf_0based is not None),
            keep_eigenvectors=keep_eigenvectors,
            wf_indices_0based=wf_0based,
        )
        assert sym.k1_1d is not None and sym.k2_1d is not None and sym.k3_1d is not None

        ef, ef_known = resolve_fermi_energy(
            self.config,  # type: ignore[arg-type]
            wout=self.wout,
            logger=self.logger,
        )

        weights_3d: np.ndarray | None = None
        velocity_3d: np.ndarray | None = None
        evecs_3d: np.ndarray | None = None

        if self.config.fermi_velocity:
            assert vel_cell is not None
            try:
                energies_ibz, vel_ibz, evecs_ibz = solve_hr_bands_and_velocity(
                    self.hr,
                    k_ibz_frac,
                    vel_cell,
                    keep_eigenvectors=keep_eigenvectors,
                )
            except Fermi2DError as exc:
                raise Fermi3DError(str(exc)) from exc
            velocity_3d = sym.unpack_scalar(vel_ibz)
        else:
            energies_ibz, weights_ibz, evecs_ibz = solve_hr_kpoints(
                self.hr,
                k_ibz_frac,
                wf_indices_0based=wf_0based,
                keep_eigenvectors=keep_eigenvectors,
            )
            if weights_ibz is not None:
                weights_3d = sym.unpack_scalar(weights_ibz)

        energies_3d = sym.unpack_scalar(energies_ibz)
        if evecs_ibz is not None:
            evecs_3d = sym.unpack_eigenvectors(evecs_ibz)

        elapsed = time.perf_counter() - t0
        result = Fermi3DResult(
            k1_1d=sym.k1_1d,
            k2_1d=sym.k2_1d,
            k3_1d=sym.k3_1d,
            energies=energies_3d,
            fermi_energy=ef,
            fermi_energy_known=ef_known,
            eigenvectors=evecs_3d,
            weights=weights_3d,
            wf_indices_0based=wf_0based if weights_3d is not None else None,
            fermi_velocity=velocity_3d,
            symmetry=sym,
        )

        crossing = result.crossing_bands(ef)
        if not crossing:
            self.logger.warning(
                "No bands cross E_F=%.4f eV on the %dx%dx%d 3D grid "
                "(energy range: [%.4f, %.4f] eV).",
                ef,
                nx,
                ny,
                nz,
                float(np.min(energies_3d)),
                float(np.max(energies_3d)),
            )

        self.logger.info(
            "Computed fermi3D: %dx%dx%d=%d k-points (%d IBZ, tr_symm=%s, crystal_sym=%s) "
            "x %d Wannier bands (crossing_bands=%s, keep_eigenvectors=%s) in %.3f s "
            "[E_min=%.4f, E_max=%.4f eV].",
            nx,
            ny,
            nz,
            n_k,
            sym.n_ibz,
            sym.active_tr,
            sym.active_crystal_sym,
            self.hr.num_wann,
            [b + 1 for b in crossing],
            keep_eigenvectors,
            elapsed,
            float(np.min(energies_3d)),
            float(np.max(energies_3d)),
        )
        return result


class Fermi3DPlotter:
    """Matplotlib 3D renderer for 3D Fermi surfaces (plain, weighted, or velocity-colored)."""

    def __init__(
        self,
        result: Fermi3DResult | Fermi3DShell,
        config: Fermi3DConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.result = result
        self.config = config
        self.wout = wout if wout is not None else config.wout
        self.logger = configure_logging(config.verbosity, logger=logger)

    def _effective_fermi(self, fermi_energy: float | None) -> float:
        return self.result.fermi_energy if fermi_energy is None else float(fermi_energy)

    def _setup_axes(
        self,
        ax: Axes3D,
        *,
        bz: bool,
        gamma_centered: bool,
        fermi_energy: float,
        elev: float,
        azim: float,
    ) -> None:
        """Draw the 1st-BZ wireframe (or fractional box), set labels, aspect, and view angle."""
        if bz:
            poly = self.result.bz_polyhedron
            assert poly is not None
            verts = poly.vertices_cart
            for i, j in poly.edges:
                ax.plot(
                    [verts[i, 0], verts[j, 0]],
                    [verts[i, 1], verts[j, 1]],
                    [verts[i, 2], verts[j, 2]],
                    color="#222222",
                    linewidth=1.0,
                    alpha=0.85,
                )
            mins = np.min(verts, axis=0)
            maxs = np.max(verts, axis=0)
            pad = 0.05 * np.max(maxs - mins)
            ax.set_xlim(mins[0] - pad, maxs[0] + pad)
            ax.set_ylim(mins[1] - pad, maxs[1] + pad)
            ax.set_zlim(mins[2] - pad, maxs[2] + pad)
            spans = np.maximum(maxs - mins + 2.0 * pad, 1e-6)
            ax.set_box_aspect(spans)
            ax.set_xlabel(r"$k_x\ (\mathrm{\AA}^{-1})$")
            ax.set_ylabel(r"$k_y\ (\mathrm{\AA}^{-1})$")
            ax.set_zlabel(r"$k_z\ (\mathrm{\AA}^{-1})$")
            region = "1st BZ"
        else:
            lo, hi = (-0.5, 0.5) if gamma_centered else (0.0, 1.0)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_zlim(lo, hi)
            ax.set_box_aspect((1.0, 1.0, 1.0))
            ax.set_xlabel(r"$k_1$ (frac.)")
            ax.set_ylabel(r"$k_2$ (frac.)")
            ax.set_zlabel(r"$k_3$ (frac.)")
            region = r"$\Gamma$-centered" if gamma_centered else "fractional [0, 1]^3"

        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"3D Fermi Surface ({region}, $E_F = {fermi_energy:.4f}$ eV)")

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
            self.logger.info("Saved 3D Fermi-surface figure to: %s", out_path)
            plt.close(fig)
            return

        if show:
            fig.show()
            if block:
                plt.show(block=True)

    def _log_triangle_budget(self, total_tris: int) -> None:
        if total_tris > 50_000:
            self.logger.warning(
                "Rendering %d triangles in Matplotlib 3D; interactive rotation may be slow. "
                "Consider a coarser --nk grid or exporting with --bxsf for external 3D viewers.",
                total_tris,
            )

    def simplePlot(
        self,
        meshes: dict[int, FermiSurfaceMesh],
        *,
        bz: bool,
        gamma_centered: bool,
        fermi_energy: float | None = None,
        elev: float | None = None,
        azim: float | None = None,
        alpha: float = 0.85,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes3D]:
        """Render 3D Fermi-surface sheets colored by band index."""
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        ef = self._effective_fermi(fermi_energy)
        eff_elev = DEFAULT_ELEV if elev is None else float(elev)
        eff_azim = DEFAULT_AZIM if azim is None else float(azim)
        out_path = savefig if savefig is not None else self.config.savefig

        fig = plt.figure(figsize=(7.6, 6.4))
        ax: Axes3D = fig.add_subplot(111, projection="3d")
        self._setup_axes(
            ax,
            bz=bz,
            gamma_centered=gamma_centered,
            fermi_energy=ef,
            elev=eff_elev,
            azim=eff_azim,
        )

        palette = mpl.colormaps["tab10"]
        legend_handles: list[Patch] = []
        total_tris = 0

        for idx, (band_idx, mesh) in enumerate(sorted(meshes.items())):
            if mesh.faces.shape[0] == 0:
                continue
            color = palette(idx % 10)
            tri_verts = mesh.vertices[mesh.faces]
            total_tris += tri_verts.shape[0]
            poly_col = Poly3DCollection(
                tri_verts,
                facecolors=color,
                alpha=alpha,
                shade=True,
            )
            poly_col.set_edgecolor("none")
            ax.add_collection3d(poly_col)
            legend_handles.append(Patch(facecolor=color, label=f"Band {band_idx + 1}"))

        self._log_triangle_budget(total_tris)
        if legend_handles:
            ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

        fig.tight_layout()
        self.logger.info(
            "Prepared fermi3D simplePlot (%d sheets, %d triangles, bz=%s, gamma=%s, "
            "E_F=%.4f eV, elev=%.1f, azim=%.1f).",
            len(legend_handles),
            total_tris,
            bz,
            gamma_centered,
            ef,
            eff_elev,
            eff_azim,
        )
        self._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax

    def _render_colored_meshes(
        self,
        meshes: dict[int, FermiSurfaceMesh],
        *,
        colorbar_label: str,
        default_clim: tuple[float, float] | None,
        plot_name: str,
        bz: bool,
        gamma_centered: bool,
        fermi_energy: float | None,
        elev: float | None,
        azim: float | None,
        colormap: str | None,
        color_limits: tuple[float, float] | None,
        alpha: float,
        savefig: Path | None,
        show: bool,
        block: bool,
    ) -> tuple[Figure, Axes3D]:
        """Shared renderer for scalar-colored 3D Fermi sheets (Wannier weights or |grad_k E|)."""
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        cmap_name = (
            colormap
            if colormap is not None
            else (self.config.colormap if self.config.colormap is not None else DEFAULT_COLORMAP)
        )
        if cmap_name not in mpl.colormaps:
            raise Fermi3DError(
                f"Unknown matplotlib colormap {cmap_name!r}. "
                "Use a valid matplotlib colormap name (e.g. 'viridis', 'plasma', 'inferno', 'coolwarm', 'jet')."
            )

        ef = self._effective_fermi(fermi_energy)
        eff_elev = DEFAULT_ELEV if elev is None else float(elev)
        eff_azim = DEFAULT_AZIM if azim is None else float(azim)
        out_path = savefig if savefig is not None else self.config.savefig

        tri_list: list[np.ndarray] = []
        val_list: list[np.ndarray] = []
        for _, mesh in sorted(meshes.items()):
            if mesh.faces.shape[0] == 0:
                continue
            if mesh.vertex_values is None:
                raise Fermi3DError(
                    f"{plot_name} requires per-vertex scalar values on FermiSurfaceMesh."
                )
            tri_list.append(mesh.vertices[mesh.faces])
            val_list.append(np.mean(mesh.vertex_values[mesh.faces], axis=1))

        clim = color_limits if color_limits is not None else self.config.color_limits
        if clim is not None:
            cmin, cmax = clim
        elif default_clim is not None:
            cmin, cmax = default_clim
        elif val_list:
            all_v = np.concatenate(val_list)
            cmin = float(np.min(all_v))
            cmax = float(np.max(all_v))
            if cmax <= cmin + 1e-12:
                cmax = cmin + 1.0
        else:
            cmin, cmax = (0.0, 1.0)

        cmap = mpl.colormaps[cmap_name]
        norm = Normalize(vmin=cmin, vmax=cmax, clip=True)

        fig = plt.figure(figsize=(8.2, 6.4))
        ax: Axes3D = fig.add_subplot(111, projection="3d")
        self._setup_axes(
            ax,
            bz=bz,
            gamma_centered=gamma_centered,
            fermi_energy=ef,
            elev=eff_elev,
            azim=eff_azim,
        )

        total_tris = 0
        max_val = 0.0
        if tri_list:
            all_tris = np.concatenate(tri_list, axis=0)
            all_vals = np.concatenate(val_list, axis=0)
            total_tris = all_tris.shape[0]
            max_val = float(np.max(all_vals))
            facecolors = cmap(norm(all_vals))
            poly_col = Poly3DCollection(
                all_tris,
                facecolors=facecolors,
                alpha=alpha,
                shade=True,
            )
            poly_col.set_edgecolor("none")
            ax.add_collection3d(poly_col)

        self._log_triangle_budget(total_tris)
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax, shrink=0.72, pad=0.08)
        cbar.set_label(colorbar_label)

        fig.tight_layout()
        self.logger.info(
            "Prepared fermi3D %s (%d triangles, bz=%s, gamma=%s, E_F=%.4f eV, "
            "cmap=%s, clim=(%.3f, %.3f), max_val=%.4f, elev=%.1f, azim=%.1f).",
            plot_name,
            total_tris,
            bz,
            gamma_centered,
            ef,
            cmap_name,
            cmin,
            cmax,
            max_val,
            eff_elev,
            eff_azim,
        )
        self._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax

    def weightedPlot(
        self,
        meshes: dict[int, FermiSurfaceMesh],
        *,
        bz: bool,
        gamma_centered: bool,
        fermi_energy: float | None = None,
        elev: float | None = None,
        azim: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        wf_indices_1based: tuple[int, ...] | None = None,
        alpha: float = 0.9,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes3D]:
        """Render 3D Fermi-surface sheets colored by Wannier orbital weight."""
        wf_1b = wf_indices_1based if wf_indices_1based is not None else self.config.wf_indices_1based
        if wf_1b is not None:
            wf_str = ",".join(str(i) for i in wf_1b)
            if len(wf_str) > 24:
                wf_str = f"{len(wf_1b)} WFs"
            label = f"Wannier weight (WF: {wf_str})"
        else:
            label = "Wannier projection weight"

        return self._render_colored_meshes(
            meshes,
            colorbar_label=label,
            default_clim=DEFAULT_COLOR_LIMITS,
            plot_name="weightedPlot",
            bz=bz,
            gamma_centered=gamma_centered,
            fermi_energy=fermi_energy,
            elev=elev,
            azim=azim,
            colormap=colormap,
            color_limits=color_limits,
            alpha=alpha,
            savefig=savefig,
            show=show,
            block=block,
        )

    def velocityPlot(
        self,
        meshes: dict[int, FermiSurfaceMesh],
        *,
        bz: bool,
        gamma_centered: bool,
        fermi_energy: float | None = None,
        elev: float | None = None,
        azim: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        alpha: float = 0.9,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes3D]:
        """Render 3D Fermi-surface sheets colored by :math:`|\\nabla_{\\mathbf{k}} E|` (eV·Å)."""
        return self._render_colored_meshes(
            meshes,
            colorbar_label=r"$|\nabla_{\mathbf{k}} E|$ (eV$\cdot\mathrm{\AA}$)",
            default_clim=None,
            plot_name="velocityPlot",
            bz=bz,
            gamma_centered=gamma_centered,
            fermi_energy=fermi_energy,
            elev=elev,
            azim=azim,
            colormap=colormap,
            color_limits=color_limits,
            alpha=alpha,
            savefig=savefig,
            show=show,
            block=block,
        )


class Fermi3DWorkflow:
    """Stateful 3D Fermi-surface workflow separating setup, diagonalization, export, and plotting.

    Example::

        wf_f3d = Fermi3DWorkflow(config)
        wf_f3d.run(grid=(31, 31, 31), keep_eigenvectors=False)
        wf_f3d.export_bxsf("wannier90.bxsf")
        fig, ax = wf_f3d.plot(bz=True, elev=25, azim=-45, show=False)
    """

    def __init__(
        self,
        config: Fermi3DConfig,
        *,
        hr: HRData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)
        self.hr: HRData | None = hr
        self.result: Fermi3DResult | None = None
        self.shell: Fermi3DShell | None = None

        if (
            self.hr is None
            and self.config.hr_path is not None
            and self.config.input_fs_path is None
        ):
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
            self.hr is not None
            and self.config.wout is not None
            and self.config.wout.num_wann is not None
            and self.config.wout.num_wann != self.hr.num_wann
        ):
            raise Fermi3DError(
                f"Mismatch between .wout num_wann ({self.config.wout.num_wann}) and "
                f"_hr.dat num_wann ({self.hr.num_wann})."
            )

    def run(
        self,
        *,
        grid: tuple[int, int, int] | None = None,
        refine: int | Sequence[int] | None = _UNSET,
        shell_window: float | None = _UNSET,
        keep_eigenvectors: bool = False,
        tr_symm: bool | None = _UNSET,
        use_sym: bool = _UNSET,
    ) -> Fermi3DResult | Fermi3DShell:
        """Compute coarse 3D bands (and optional refined :class:`Fermi3DShell`), or load ``.bxsf``/``.npz``.

        - Default ``refine=0``: computes standard coarse :class:`Fermi3DResult` only.
        - ``refine=N`` (``N >= 1``, including ``N=1``): builds a sparse active-voxel
          :class:`Fermi3DShell` guided by the coarse grid (stored on both ``self.shell``
          and ``self.result.shell``).
        - ``config.input_fs_path`` (``--in-fs``): loads a saved ``.npz`` shell after
          verifying the required ``fermi_energy`` and physical system consistency.
        """
        if refine is not _UNSET:
            self.config.refine = _normalize_refine_spec(refine)
        if shell_window is not _UNSET:
            self.config.shell_window = None if shell_window is None else float(shell_window)
        if grid is not None:
            if len(grid) != 3:
                raise Fermi3DError(
                    f"Invalid 3D grid {grid!r}: expected a 3-tuple (nx, ny, nz)."
                )
            self.config.grid = (int(grid[0]), int(grid[1]), int(grid[2]))
            self.config.grid_explicit = True
        if tr_symm is not _UNSET:
            self.config.tr_symm = tr_symm
        if use_sym is not _UNSET:
            self.config.use_sym = bool(use_sym)

        self.config.validate()

        if self.config.input_fs_path is not None:
            # Resolve required Fermi energy from explicit config or .wout (must NOT default to 0.0!).
            req_ef: float | None = self.config.fermi_energy
            if req_ef is None and self.config.wout is not None:
                req_ef = self.config.wout.fermi_energy
            self.shell = load_fermi3d_shell(
                self.config.input_fs_path,
                fermi_energy=req_ef,
                wout=self.config.wout,
                hr=self.hr,
                spin_metadata=self.config.spin_metadata,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )
            self.result = None
            return self.shell

        if self.config.input_bxsf_path is not None:
            self.result = read_bxsf(
                self.config.input_bxsf_path,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )
            validate_bxsf_consistency(
                self.result,
                bxsf_path=self.config.input_bxsf_path,
                hr=self.hr,
                wout=self.config.wout,
                expected_grid=self.config.grid if self.config.grid_explicit else None,
                expected_fermi_energy=self.config.fermi_energy,
                logger=self.logger,
            )
            if self.config.fermi_energy is not None:
                self.result.fermi_energy = float(self.config.fermi_energy)
                self.result.fermi_energy_known = True
        else:
            assert self.hr is not None
            calculator = Fermi3DCalculator(
                self.hr,
                self.config,
                wout=self.config.wout,
                logger=self.logger,
            )
            try:
                self.result = calculator.run(keep_eigenvectors=keep_eigenvectors)
            except SymmetryError as exc:
                raise Fermi3DError(str(exc)) from exc

        if self.config.refine_enabled:
            assert self.result is not None
            self.shell = refine_fermi3d_shell(
                self.result,
                refine=self.config.refine_tuple,
                hr=self.hr,
                wout=self.config.wout,
                spin_metadata=self.config.spin_metadata,
                fermi_energy=self.result.fermi_energy,
                shell_window=self.config.shell_window,
                wf_indices_0based=self.config.wf_indices_0based,
                compute_velocity=self.config.fermi_velocity,
                tr_symm=self.config.tr_symm,
                use_sym=self.config.use_sym,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )
            self.result.shell = self.shell
        else:
            self.shell = None

        return self.result

    def save_shell(self, path: str | Path) -> Path:
        """Save ``self.shell`` (refined sparse voxel grid) to ``.npz``."""
        if self.shell is None:
            raise Fermi3DError(
                "No refined Fermi3DShell available to save; run with refine >= 1 (e.g. --refine 2) "
                "or load one with --in-fs first."
            )
        return save_fermi3d_shell(path, self.shell, logger=self.logger)

    def export_bxsf(
        self,
        path: str | Path,
        *,
        fermi_energy: float | None = None,
        only_crossing: bool = True,
    ) -> Path:
        """Write an XCrySDen / Wannier90 ``.bxsf`` file strictly from the coarse ``self.result`` grid."""
        if self.result is None:
            raise Fermi3DError(
                "export_bxsf() requires a coarse 3D grid (self.result); .bxsf export is "
                "always performed on the coarse grid, not on a sparse .npz shell."
            )
        cell = _extract_lattice_vectors(self.config.wout, purpose=".bxsf export")
        return write_bxsf(
            path,
            self.result,
            cell,
            fermi_energy=fermi_energy,
            only_crossing=only_crossing,
            logger=self.logger,
        )

    def _resolve_bz_polyhedron(self, target: Fermi3DResult | Fermi3DShell) -> BZPolyhedron3D:
        if target.bz_polyhedron is None:
            if self.config.wout is not None and self.config.wout.lattice_vectors is not None:
                cell = _extract_lattice_vectors(
                    self.config.wout, purpose="3D 1st Brillouin zone (--bz) extraction"
                )
            elif isinstance(target, Fermi3DShell) and target.lattice_vectors is not None:
                cell = target.lattice_vectors
            elif target.recip_vectors is not None:
                cell = 2.0 * np.pi * np.linalg.inv(target.recip_vectors).T
            else:
                cell = _extract_lattice_vectors(
                    self.config.wout, purpose="3D 1st Brillouin zone (--bz) extraction"
                )
            target.bz_polyhedron = compute_bz_polyhedron(cell)
        return target.bz_polyhedron

    def extract_surface(
        self,
        *,
        fermi_energy: float | None = None,
        bz: bool | None = None,
        gamma_centered: bool | None = None,
        scalar_field: np.ndarray | None = None,
        use_shell: bool | None = None,
    ) -> dict[int, FermiSurfaceMesh]:
        """Extract 3D Fermi-surface meshes from ``self.shell`` (when refined/loaded) or ``self.result``."""
        want_shell = (self.shell is not None) if use_shell is None else bool(use_shell)
        if want_shell:
            if self.shell is None:
                raise Fermi3DError("No refined Fermi3DShell is available; run with refine >= 1.")
            shell = self.shell
            use_bz = self.config.bz if bz is None else bool(bz)
            use_gamma = (
                self.config.gamma_centered if gamma_centered is None else bool(gamma_centered)
            )
            ef = shell.fermi_energy if fermi_energy is None else float(fermi_energy)
            poly = self._resolve_bz_polyhedron(shell) if use_bz else None

            meshes: dict[int, FermiSurfaceMesh] = {}
            for col in range(shell.band_indices.size):
                sc_col = scalar_field[:, col] if scalar_field is not None else None
                mesh = extract_shell_isosurface_mesh(
                    shell,
                    band_col=col,
                    fermi_energy=ef,
                    scalar_col=sc_col,
                    bz=use_bz,
                    gamma_centered=use_gamma,
                    bz_polyhedron=poly,
                )
                if mesh.faces.shape[0] > 0:
                    meshes[int(shell.band_indices[col])] = mesh
            shell.meshes = meshes
            return meshes

        if self.result is None:
            raise Fermi3DError("Fermi3DWorkflow.run() must be called before extract_surface().")

        use_bz = self.config.bz if bz is None else bool(bz)
        use_gamma = self.config.gamma_centered if gamma_centered is None else bool(gamma_centered)
        ef = self.result.fermi_energy if fermi_energy is None else float(fermi_energy)
        poly = self._resolve_bz_polyhedron(self.result) if use_bz else None

        e_rel = self.result.shifted_energies(ef)
        crossing = self.result.crossing_bands(ef)
        meshes = {}
        for b in crossing:
            sc_b = scalar_field[:, :, :, b] if scalar_field is not None else None
            mesh = extract_isosurface_mesh(
                e_rel[:, :, :, b],
                band_index=b,
                scalar_3d=sc_b,
                bz=use_bz,
                gamma_centered=use_gamma,
                bz_polyhedron=poly,
            )
            if mesh.faces.shape[0] > 0:
                meshes[b] = mesh

        self.result.meshes = meshes
        return meshes

    def plot(
        self,
        *,
        wf: str | Sequence[str | int] | None = _UNSET,
        fermi_velocity: bool = _UNSET,
        fermi_energy: float | None = None,
        bz: bool | None = None,
        gamma_centered: bool | None = None,
        elev: float | None = None,
        azim: float | None = None,
        colormap: str | None = None,
        color_limits: tuple[float, float] | None = None,
        alpha: float = 0.85,
        savefig: str | Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes3D]:
        """Plot 3D Fermi surface from ``self.shell`` (when refined/loaded) or ``self.result``."""
        if self.result is None and self.shell is None:
            raise Fermi3DError("Fermi3DWorkflow.run() must be called before plot().")

        if color_limits is not None and color_limits[0] >= color_limits[1]:
            raise Fermi3DError(
                f"Invalid color limits {color_limits}: CMIN must be strictly less than CMAX."
            )

        if wf is not _UNSET and wf is not None and fermi_velocity is True:
            raise Fermi3DError(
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
                raise Fermi3DError(str(exc)) from exc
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

        use_bz = self.config.bz if bz is None else bool(bz)
        use_gamma = self.config.gamma_centered if gamma_centered is None else bool(gamma_centered)
        eff_elev = self.config.elev if elev is None else float(elev)
        eff_azim = self.config.azim if azim is None else float(azim)
        out_path = Path(savefig) if savefig is not None else None

        scalar_field: np.ndarray | None = None
        active_target: Fermi3DResult | Fermi3DShell

        if self.shell is not None:
            active_target = self.shell
            if use_velocity:
                if self.shell.fermi_velocity is None:
                    raise Fermi3DError(
                        "Fermi velocity was not computed for this Fermi3DShell; "
                        "run with --velocity / fermi_velocity=True."
                    )
                scalar_field = self.shell.fermi_velocity
            elif wf_1based is not None:
                wf_0based = tuple(i - 1 for i in wf_1based)
                if self.shell.weights is None or self.shell.wf_indices_0based != wf_0based:
                    raise Fermi3DError(
                        "Requested Wannier weights were not computed for this Fermi3DShell; "
                        "set wf_raw on Fermi3DConfig before run()."
                    )
                scalar_field = self.shell.weights
            meshes = self.extract_surface(
                fermi_energy=fermi_energy,
                bz=use_bz,
                gamma_centered=use_gamma,
                scalar_field=scalar_field,
                use_shell=True,
            )
        else:
            assert self.result is not None
            active_target = self.result
            if use_velocity:
                if self.result.fermi_velocity is None:
                    if self.hr is None:
                        raise Fermi3DError(
                            "Cannot compute Fermi velocity without a tight-binding Hamiltonian (--hr)."
                        )
                    if self.result.eigenvectors is None:
                        raise Fermi3DError(
                            "Eigenvectors were not kept during Fermi3DWorkflow.run(); "
                            "re-run with keep_eigenvectors=True (or set fermi_velocity=True "
                            "on Fermi3DConfig before run()) to compute |grad_k E| without re-diagonalizing."
                        )
                    vel_cell = _extract_lattice_vectors(
                        self.config.wout, purpose="Fermi-velocity (--velocity) calculation"
                    )
                    nx, ny, nz = self.result.grid
                    g1, g2, g3 = np.meshgrid(
                        self.result.k1_1d, self.result.k2_1d, self.result.k3_1d, indexing="ij"
                    )
                    k_flat = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
                    evec_flat = self.result.eigenvectors.reshape(
                        nx * ny * nz, self.hr.num_wann, self.hr.num_wann
                    )
                    vel_flat = compute_velocity_from_eigenvectors(
                        self.hr, k_flat, evec_flat, vel_cell
                    )
                    self.result.fermi_velocity = vel_flat.reshape(nx, ny, nz, self.hr.num_wann)
                scalar_field = self.result.fermi_velocity
            elif wf_1based is not None:
                if self.hr is None:
                    raise Fermi3DError(
                        "Cannot compute Wannier orbital weights without a tight-binding Hamiltonian (--hr)."
                    )
                if wf_1based[-1] > self.hr.num_wann:
                    raise Fermi3DError(
                        f"Wannier function index {wf_1based[-1]} exceeds num_wann={self.hr.num_wann} "
                        f"(valid 1-based range: 1..{self.hr.num_wann})."
                    )
                wf_0based = tuple(i - 1 for i in wf_1based)
                if self.result.weights is None or self.result.wf_indices_0based != wf_0based:
                    if self.result.eigenvectors is None:
                        raise Fermi3DError(
                            "Eigenvectors were not kept during Fermi3DWorkflow.run(); "
                            "re-run with keep_eigenvectors=True (or set wf_raw on Fermi3DConfig "
                            "before run()) to compute Wannier projections without re-diagonalizing."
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
                scalar_field = self.result.weights

            meshes = self.extract_surface(
                fermi_energy=fermi_energy,
                bz=use_bz,
                gamma_centered=use_gamma,
                scalar_field=scalar_field,
                use_shell=False,
            )

        plotter = Fermi3DPlotter(
            active_target,
            self.config,
            wout=self.config.wout,
            logger=self.logger,
        )

        if use_velocity:
            return plotter.velocityPlot(
                meshes,
                bz=use_bz,
                gamma_centered=use_gamma,
                fermi_energy=fermi_energy,
                elev=eff_elev,
                azim=eff_azim,
                colormap=colormap,
                color_limits=color_limits,
                alpha=alpha,
                savefig=out_path,
                show=show,
                block=block,
            )

        if wf_1based is not None:
            return plotter.weightedPlot(
                meshes,
                bz=use_bz,
                gamma_centered=use_gamma,
                fermi_energy=fermi_energy,
                elev=eff_elev,
                azim=eff_azim,
                colormap=colormap,
                color_limits=color_limits,
                wf_indices_1based=wf_1based,
                alpha=alpha,
                savefig=out_path,
                show=show,
                block=block,
            )

        return plotter.simplePlot(
            meshes,
            bz=use_bz,
            gamma_centered=use_gamma,
            fermi_energy=fermi_energy,
            elev=eff_elev,
            azim=eff_azim,
            alpha=alpha,
            savefig=out_path,
            show=show,
            block=block,
        )


def run_fermi3d_workflow(
    config: Fermi3DConfig,
    *,
    keep_eigenvectors: bool = False,
    show: bool = True,
    block: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[Fermi3DResult | Fermi3DShell, Figure | None, Axes3D | None]:
    """Convenience wrapper executing :class:`Fermi3DWorkflow` ``run()``, optional exports, and ``plot()``."""
    workflow = Fermi3DWorkflow(config, logger=logger)
    result = workflow.run(keep_eigenvectors=keep_eigenvectors)
    if config.bxsf_path is not None:
        workflow.export_bxsf(config.bxsf_path, only_crossing=not config.all_bands)
    if config.out_fs_path is not None:
        workflow.save_shell(config.out_fs_path)
    if config.no_plot:
        return result, None, None
    fig, ax = workflow.plot(show=show, block=block)
    return result, fig, ax
