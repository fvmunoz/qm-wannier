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


@dataclass
class Fermi3DConfig:
    """Validated configuration for the ``fermi3D`` calculation, export, and plotting workflow."""

    wout: WoutData | None = None
    spin_metadata: SpinMetadata | None = None
    hr_path: Path | None = None
    input_bxsf_path: Path | None = None
    grid: tuple[int, int, int] = DEFAULT_FERMI3D_GRID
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
    all_bands: bool = False
    no_plot: bool = False
    tr_symm: bool | None = None
    use_sym: bool = True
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
        """Validate grid dimensions, Wannier indices, color limits, and options."""
        if self.hr_path is not None and self.input_bxsf_path is not None:
            raise Fermi3DError(
                "Options --hr and --in-bxsf/--input-bxsf are mutually exclusive; provide only one."
            )
        if self.hr_path is None and self.input_bxsf_path is None:
            raise Fermi3DError(
                "One of --hr (seedname_hr.dat) or --in-bxsf (.bxsf) must be provided for fermi3D."
            )
        if self.input_bxsf_path is not None and (self.wf_raw is not None or self.fermi_velocity):
            raise Fermi3DError(
                "Options --wf and --velocity require a tight-binding Hamiltonian (--hr) "
                "and cannot be computed from a .bxsf energy grid alone."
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


def _marching_tetrahedra_unit_cell(
    e_rel_3d: np.ndarray,
    scalar_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract oriented isosurface triangles at ``e_rel_3d == 0`` on periodic ``[0, 1]^3``.

    Args:
        e_rel_3d: Shifted band energies ``E - E_F`` on ``[0, 1)^3``, shape ``(nx, ny, nz)``.
        scalar_3d: Optional scalar field on ``[0, 1)^3``, shape ``(nx, ny, nz)``.

    Returns:
        ``(tris_frac, tri_scalars)`` where ``tris_frac`` has shape ``(M, 3, 3)`` in
        fractional ``[0, 1]^3`` and ``tri_scalars`` has shape ``(M, 3)`` or ``None``.
    """
    nx, ny, nz = e_rel_3d.shape
    if float(np.min(e_rel_3d)) > 0.0 or float(np.max(e_rel_3d)) < 0.0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
        return empty_t, empty_s

    # Wrap periodic endpoints to (nx+1, ny+1, nz+1) covering [0, 1]^3 seamlessly.
    e_pad = _pad_periodic_3d(e_rel_3d)
    # Deterministic infinitesimal perturbation prevents exact zero-vertex degeneracies.
    e_pad = np.where(e_pad == 0.0, 1e-14, e_pad)
    s_pad = _pad_periodic_3d(scalar_3d) if scalar_3d is not None else None

    # Gather all 8 corner values per voxel: shape (nx, ny, nz, 8).
    corners_e = np.empty((nx, ny, nz, 8), dtype=np.float64)
    for c, (dx, dy, dz) in enumerate(_CUBE_CORNER_OFFSETS):
        corners_e[..., c] = e_pad[dx : dx + nx, dy : dy + ny, dz : dz + nz]

    # Quick voxel-level culling: only voxels that straddle zero can emit triangles.
    v_min = np.min(corners_e, axis=-1)
    v_max = np.max(corners_e, axis=-1)
    active = np.argwhere((v_min <= 0.0) & (v_max >= 0.0))  # (N_act, 3)
    if active.shape[0] == 0:
        empty_t = np.empty((0, 3, 3), dtype=np.float64)
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
        return empty_t, empty_s

    ix = active[:, 0]
    iy = active[:, 1]
    iz = active[:, 2]

    # Active voxel corner energies: (N_act, 8) -> expand to 6 Kuhn tets: (N_act*6, 4).
    act_e = corners_e[ix, iy, iz]  # (N_act, 8)
    tet_e = act_e[:, _KUHN_TETS].reshape(-1, 4)

    # Active tetrahedron fractional coordinates: (N_act*6, 4, 3).
    scale = np.array([1.0 / nx, 1.0 / ny, 1.0 / nz], dtype=np.float64)
    tet_offsets = _CUBE_CORNER_OFFSETS[_KUHN_TETS]  # (6, 4, 3)
    tet_coords = (
        active[:, np.newaxis, np.newaxis, :] + tet_offsets[np.newaxis, :, :, :]
    ).reshape(-1, 4, 3) * scale

    tet_sc: np.ndarray | None = None
    if s_pad is not None:
        act_sc = np.empty((active.shape[0], 8), dtype=np.float64)
        for c, (dx, dy, dz) in enumerate(_CUBE_CORNER_OFFSETS):
            act_sc[:, c] = s_pad[ix + dx, iy + dy, iz + dz]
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
        empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
        return empty_t, empty_s

    all_tris = np.concatenate(out_tris, axis=0)
    all_sc = np.concatenate(out_sc, axis=0) if scalar_3d is not None else None
    return all_tris, all_sc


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
    """Extract the 3D Fermi-surface triangle mesh for one band at ``e_rel_3d == 0``.

    Supports:
        - ``bz=False, gamma_centered=False``: fractional ``[0, 1]^3`` box
        - ``bz=False, gamma_centered=True``: fractional ``[-0.5, 0.5]^3`` box
        - ``bz=True``: Cartesian **Å^-1** tiled and clipped exactly to the 1st BZ
    """
    if bz:
        if bz_polyhedron is None:
            if lattice_vectors is None:
                raise Fermi3DError(
                    "bz=True requires either bz_polyhedron or lattice_vectors."
                )
            bz_polyhedron = compute_bz_polyhedron(lattice_vectors)

        tris_frac, tri_sc = _marching_tetrahedra_unit_cell(e_rel_3d, scalar_3d=scalar_3d)
        if tris_frac.shape[0] == 0:
            return _triangles_to_indexed_mesh(
                tris_frac, tri_sc, band_index=band_index, bz=True, gamma_centered=True
            )

        # Determine integer fractional shifts needed for [0, 1]^3 + s to cover the 1st BZ.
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
            empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
            return _triangles_to_indexed_mesh(
                empty_t, empty_s, band_index=band_index, bz=True, gamma_centered=True
            )

        merged_t = np.concatenate(tiled_tris, axis=0)
        merged_s = np.concatenate(tiled_sc, axis=0) if scalar_3d is not None else None
        return _triangles_to_indexed_mesh(
            merged_t, merged_s, band_index=band_index, bz=True, gamma_centered=True
        )

    # Fractional box: [0, 1]^3 or Gamma-centered [-0.5, 0.5]^3.
    if gamma_centered:
        nx, ny, nz = e_rel_3d.shape
        # Shift indices by half a period so fractional coordinates cover [-0.5, 0.5]^3.
        # Note: for odd grids we roll and clip cleanly against [-0.5, 0.5]^3 via tiling.
        tris_frac, tri_sc = _marching_tetrahedra_unit_cell(e_rel_3d, scalar_3d=scalar_3d)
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
            empty_s = np.empty((0, 3), dtype=np.float64) if scalar_3d is not None else None
            return _triangles_to_indexed_mesh(
                empty_t, empty_s, band_index=band_index, bz=False, gamma_centered=True
            )

        merged_t = np.concatenate(tiled_tris, axis=0)
        merged_s = np.concatenate(tiled_sc, axis=0) if scalar_3d is not None else None
        return _triangles_to_indexed_mesh(
            merged_t, merged_s, band_index=band_index, bz=False, gamma_centered=True
        )

    tris_frac, tri_sc = _marching_tetrahedra_unit_cell(e_rel_3d, scalar_3d=scalar_3d)
    return _triangles_to_indexed_mesh(
        tris_frac, tri_sc, band_index=band_index, bz=False, gamma_centered=False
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
        result: Fermi3DResult,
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

        if self.hr is None and self.config.input_bxsf_path is None:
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
        keep_eigenvectors: bool = False,
        tr_symm: bool | None = _UNSET,
        use_sym: bool = _UNSET,
    ) -> Fermi3DResult:
        """Diagonalize :math:`H(\\mathbf{k})` across the 3D periodic mesh, or load ``input_bxsf_path``.

        Eigenvectors are not stored by default (``keep_eigenvectors=False``) to
        avoid excessive memory consumption on 3D grids. When ``config.input_bxsf_path``
        is set, populates ``self.result`` directly from the ``.bxsf`` file instead
        of diagonalizing.
        """
        if self.config.input_bxsf_path is not None:
            self.result = read_bxsf(
                self.config.input_bxsf_path,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )
            if self.config.fermi_energy is not None:
                self.result.fermi_energy = float(self.config.fermi_energy)
                self.result.fermi_energy_known = True
            return self.result

        if grid is not None:
            if len(grid) != 3:
                raise Fermi3DError(
                    f"Invalid 3D grid {grid!r}: expected a 3-tuple (nx, ny, nz)."
                )
            self.config.grid = (int(grid[0]), int(grid[1]), int(grid[2]))
        if tr_symm is not _UNSET:
            self.config.tr_symm = tr_symm
        if use_sym is not _UNSET:
            self.config.use_sym = bool(use_sym)

        self.config.validate()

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
        return self.result

    def export_bxsf(
        self,
        path: str | Path,
        *,
        fermi_energy: float | None = None,
        only_crossing: bool = True,
    ) -> Path:
        """Write an XCrySDen / Wannier90 ``.bxsf`` file from ``self.result``."""
        if self.result is None:
            raise Fermi3DError("Fermi3DWorkflow.run() must be called before export_bxsf().")
        cell = _extract_lattice_vectors(self.config.wout, purpose=".bxsf export")
        return write_bxsf(
            path,
            self.result,
            cell,
            fermi_energy=fermi_energy,
            only_crossing=only_crossing,
            logger=self.logger,
        )

    def extract_surface(
        self,
        *,
        fermi_energy: float | None = None,
        bz: bool | None = None,
        gamma_centered: bool | None = None,
        scalar_field: np.ndarray | None = None,
    ) -> dict[int, FermiSurfaceMesh]:
        """Extract 3D Fermi-surface meshes for all crossing bands without mutating raw energies."""
        if self.result is None:
            raise Fermi3DError("Fermi3DWorkflow.run() must be called before extract_surface().")

        use_bz = self.config.bz if bz is None else bool(bz)
        use_gamma = self.config.gamma_centered if gamma_centered is None else bool(gamma_centered)
        ef = self.result.fermi_energy if fermi_energy is None else float(fermi_energy)

        poly: BZPolyhedron3D | None = None
        if use_bz:
            if self.result.bz_polyhedron is None:
                if self.config.wout is not None and self.config.wout.lattice_vectors is not None:
                    cell = _extract_lattice_vectors(
                        self.config.wout, purpose="3D 1st Brillouin zone (--bz) extraction"
                    )
                elif self.result.recip_vectors is not None:
                    cell = 2.0 * np.pi * np.linalg.inv(self.result.recip_vectors).T
                else:
                    cell = _extract_lattice_vectors(
                        self.config.wout, purpose="3D 1st Brillouin zone (--bz) extraction"
                    )
                self.result.bz_polyhedron = compute_bz_polyhedron(cell)
            poly = self.result.bz_polyhedron

        e_rel = self.result.shifted_energies(ef)
        crossing = self.result.crossing_bands(ef)
        meshes: dict[int, FermiSurfaceMesh] = {}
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
        """Plot 3D Fermi surface from ``self.result`` without re-diagonalizing or mutating raw data.

        Pass ``show=False`` in library mode to retrieve ``(fig, ax)`` for further
        Matplotlib customization before calling ``plt.show()`` or ``fig.savefig(...)``.
        """
        if self.result is None:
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
        )

        plotter = Fermi3DPlotter(
            self.result,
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
) -> tuple[Fermi3DResult, Figure | None, Axes3D | None]:
    """Convenience wrapper executing :class:`Fermi3DWorkflow` ``run()``, optional ``.bxsf``, and ``plot()``."""
    workflow = Fermi3DWorkflow(config, logger=logger)
    result = workflow.run(keep_eigenvectors=keep_eigenvectors)
    if config.bxsf_path is not None:
        workflow.export_bxsf(config.bxsf_path, only_crossing=not config.all_bands)
    if config.no_plot:
        return result, None, None
    fig, ax = workflow.plot(show=show, block=block)
    return result, fig, ax
