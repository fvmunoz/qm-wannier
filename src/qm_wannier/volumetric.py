"""Real-space volumetric grid I/O and conversion utilities (XCrySDen ``.xsf`` and Gaussian ``.cube``).

Separates volumetric post-processing into focused, reusable classes:
    - :class:`XsfReader`: defensive parser for XCrySDen ``.xsf`` files (crystal or
      molecular structures plus 3D real-space ``DATAGRID_3D`` fields, such as
      Wannier90 ``seedname_NNNNN.xsf`` real-space Wannier functions).
    - :class:`SupercellAtomExpander`: replicates primitive-cell atoms across
      periodic lattice translations to populate a volumetric bounding box (or
      keeps primitive atoms unchanged).
    - :class:`XsfToCubeConverter`: converts :class:`XsfData` into :class:`CubeData`,
      converting ``.xsf`` spanning vectors ``V_i`` into ``.cube`` voxel step vectors
      ``V_i / (N_i - 1)`` and applying optional atom expansion or value squaring.
    - :class:`CubeWriter`: serializes :class:`CubeData` into standard Gaussian
      ``.cube`` format (Bohr by default with positive grid counts, or Ångström with
      negative grid counts) in C/row-major (``z``-fastest) volumetric order.

Unit conventions:
    - Internal coordinates and vectors on :class:`XsfData` and :class:`CubeData`
      are always stored in **Ångström (Å)**.
    - XCrySDen ``.xsf`` files use **Ångström** and **Fortran (``x``-fastest)**
      volumetric ordering, with spanning vectors covering ``N_i - 1`` intervals.
    - Gaussian ``.cube`` files default to **Bohr** (``1 Bohr = 0.529177210903 Å``)
      and **C (``z``-fastest)** volumetric ordering, with per-voxel step vectors.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TextIO

import numpy as np

from qm_wannier.io import BOHR_TO_ANG, configure_logging

ANG_TO_BOHR: float = 1.0 / BOHR_TO_ANG
"""Conversion factor from Ångström to Bohr (:math:`a_0^{-1} \\mathrm{\\AA}`)."""

AtomMode = Literal["box", "prim"]
CubeUnits = Literal["bohr", "angstrom"]
ValueMode = Literal["raw", "square"]

_ELEMENTS_BY_Z: tuple[str, ...] = (
    "",
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

_Z_BY_SYMBOL_LOWER: dict[str, int] = {
    sym.lower(): z for z, sym in enumerate(_ELEMENTS_BY_Z) if z > 0
}


class VolumetricError(Exception):
    """Raised on malformed ``.xsf`` / ``.cube`` files or invalid conversion parameters."""


def element_to_atomic_number(token: str | int) -> tuple[str, int]:
    """Resolve an element symbol (e.g. ``'Hf'``) or atomic number (e.g. ``72``) to ``(symbol, Z)``."""
    if isinstance(token, (int, np.integer)) and not isinstance(token, bool):
        z = int(token)
        if 1 <= z < len(_ELEMENTS_BY_Z):
            return _ELEMENTS_BY_Z[z], z
        raise VolumetricError(f"Unsupported atomic number Z={z} (expected 1..{len(_ELEMENTS_BY_Z) - 1}).")

    raw = str(token).strip()
    if not raw:
        raise VolumetricError("Empty atomic species token.")
    try:
        z_int = int(raw)
    except ValueError:
        z_int = -1
    if z_int > 0:
        if z_int < len(_ELEMENTS_BY_Z):
            return _ELEMENTS_BY_Z[z_int], z_int
        raise VolumetricError(
            f"Unsupported atomic number Z={z_int} (expected 1..{len(_ELEMENTS_BY_Z) - 1})."
        )

    # Strip trailing digits if a species label like 'Hf1' or 'Te2' appears.
    letters = "".join(ch for ch in raw if ch.isalpha())
    z = _Z_BY_SYMBOL_LOWER.get(letters.lower())
    if z is None:
        raise VolumetricError(f"Unknown chemical element token {raw!r}.")
    return _ELEMENTS_BY_Z[z], z


def atomic_number_to_element(z: int) -> str:
    """Return canonical chemical symbol for atomic number ``z`` (``1..118``)."""
    sym, _ = element_to_atomic_number(int(z))
    return sym


@dataclass(frozen=True)
class GridAtom:
    """Single atomic site in Cartesian **Ångström** with resolved atomic number."""

    symbol: str
    atomic_number: int
    coords_ang: np.ndarray
    charge: float | None = None

    @property
    def effective_charge(self) -> float:
        """Nuclear/effective charge column written to Gaussian ``.cube`` files."""
        return float(self.atomic_number) if self.charge is None else float(self.charge)


@dataclass
class XsfData:
    """Parsed XCrySDen ``.xsf`` structure and 3D real-space volumetric grid (all lengths in **Å**).

    Attributes:
        source: Source file path if parsed from disk.
        comments: Header comment lines stripped of leading ``#``.
        is_crystal: ``True`` if the file declares ``CRYSTAL`` (periodic lattice).
        primvec_ang: Primitive lattice vectors as rows ``(a1, a2, a3)`` in **Å**, or ``None``.
        convvec_ang: Optional conventional lattice vectors as rows in **Å**, or ``None``.
        atoms: Parsed atomic sites (``PRIMCOORD`` or ``ATOMS``) in Cartesian **Å**.
        grid_shape: Volumetric grid dimensions ``(nx, ny, nz)``.
        origin_ang: Volumetric grid origin in Cartesian **Å**, shape ``(3,)``.
        span_vectors_ang: Full spanning vectors ``(V1, V2, V3)`` as rows in **Å**, shape ``(3, 3)``.
        values: 3D scalar field in canonical ``(nx, ny, nz)`` ``(ix, iy, iz)`` indexing
            (already reshaped from XCrySDen Fortran ``x``-fastest order).
        grid_name: Label of the selected ``DATAGRID_3D`` block.
    """

    source: Path | None
    comments: list[str] = field(default_factory=list)
    is_crystal: bool = False
    primvec_ang: np.ndarray | None = None
    convvec_ang: np.ndarray | None = None
    atoms: list[GridAtom] = field(default_factory=list)
    grid_shape: tuple[int, int, int] = (0, 0, 0)
    origin_ang: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    span_vectors_ang: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    values: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0), dtype=np.float64))
    grid_name: str = ""

    @property
    def step_vectors_ang(self) -> np.ndarray:
        """Per-voxel step vectors ``d_i = V_i / (N_i - 1)`` as rows in **Å**, shape ``(3, 3)``.

        In XCrySDen general 3D grids (including Wannier90 real-space ``.xsf`` output),
        the ``N_i`` grid nodes along axis ``i`` span ``[origin, origin + V_i]``
        inclusively, giving ``N_i - 1`` uniform intervals.
        """
        nx, ny, nz = self.grid_shape
        divs = np.array(
            [max(nx - 1, 1), max(ny - 1, 1), max(nz - 1, 1)],
            dtype=np.float64,
        )
        return self.span_vectors_ang / divs[:, np.newaxis]


@dataclass
class CubeData:
    """Gaussian ``.cube`` volumetric dataset (internal lengths in **Å**, converted on write).

    Attributes:
        comment1: First Gaussian ``.cube`` header comment line.
        comment2: Second Gaussian ``.cube`` header comment line.
        atoms: Atomic sites written to the ``.cube`` header (Cartesian **Å**).
        grid_shape: Volumetric grid dimensions ``(nx, ny, nz)``.
        origin_ang: Grid origin in Cartesian **Å**, shape ``(3,)``.
        step_vectors_ang: Per-voxel step vectors ``(d1, d2, d3)`` as rows in **Å**, shape ``(3, 3)``.
        values: 3D scalar field of shape ``(nx, ny, nz)`` in canonical ``(ix, iy, iz)`` indexing.
        units: Output length units (``"bohr"`` default with positive counts, or ``"angstrom"``
            with negative counts).
    """

    comment1: str
    comment2: str
    atoms: list[GridAtom]
    grid_shape: tuple[int, int, int]
    origin_ang: np.ndarray
    step_vectors_ang: np.ndarray
    values: np.ndarray
    units: CubeUnits = "bohr"


class XsfReader:
    """Defensive parser for XCrySDen ``.xsf`` files with 3D volumetric ``DATAGRID_3D`` blocks."""

    def __init__(
        self,
        *,
        boundary_warn_ratio: float = 0.10,
        verbosity: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.boundary_warn_ratio = float(boundary_warn_ratio)
        self.verbosity = verbosity
        self.logger = configure_logging(verbosity, logger=logger)

    def read_file(self, path: str | Path, *, grid_index: int = 0) -> XsfData:
        """Read and parse an ``.xsf`` file from disk."""
        file_path = Path(path)
        if not file_path.is_file():
            raise VolumetricError(f".xsf file not found: {file_path}")
        self.logger.info("Reading XCrySDen .xsf file: %s", file_path)
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            return self.parse_lines(fh, source=file_path, grid_index=grid_index)

    def parse_lines(
        self,
        lines: Iterable[str],
        *,
        source: Path | None = None,
        grid_index: int = 0,
    ) -> XsfData:
        """Parse an ``.xsf`` stream from any line iterable."""
        src = str(source) if source is not None else "<xsf>"
        if grid_index < 0:
            raise VolumetricError(f"grid_index must be >= 0, got {grid_index}.")

        raw_lines = list(lines)
        comments: list[str] = []
        tokens_lines: list[tuple[int, str]] = []
        for lineno, raw in enumerate(raw_lines, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                text = stripped.lstrip("#").strip()
                if text:
                    comments.append(text)
                continue
            tokens_lines.append((lineno, stripped))

        is_crystal = False
        primvec: np.ndarray | None = None
        convvec: np.ndarray | None = None
        atoms: list[GridAtom] = []
        grids: list[tuple[str, tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray]] = []

        idx = 0
        n_lines = len(tokens_lines)
        while idx < n_lines:
            lineno, line = tokens_lines[idx]
            upper = line.upper()
            parts = line.split()
            kw = parts[0].upper()

            if kw == "CRYSTAL":
                is_crystal = True
                idx += 1
                continue

            if kw in ("SLAB", "POLYMER", "MOLECULE"):
                is_crystal = False
                idx += 1
                continue

            if kw == "PRIMVEC":
                if idx + 3 >= n_lines:
                    raise VolumetricError(f"{src}:{lineno}: truncated PRIMVEC block.")
                primvec = self._parse_matrix3x3(tokens_lines[idx + 1 : idx + 4], src, "PRIMVEC")
                idx += 4
                continue

            if kw == "CONVVEC":
                if idx + 3 >= n_lines:
                    raise VolumetricError(f"{src}:{lineno}: truncated CONVVEC block.")
                convvec = self._parse_matrix3x3(tokens_lines[idx + 1 : idx + 4], src, "CONVVEC")
                idx += 4
                continue

            if kw == "PRIMCOORD":
                if idx + 1 >= n_lines:
                    raise VolumetricError(f"{src}:{lineno}: truncated PRIMCOORD header.")
                hdr_lineno, hdr_line = tokens_lines[idx + 1]
                try:
                    natoms = int(hdr_line.split()[0])
                except (ValueError, IndexError) as exc:
                    raise VolumetricError(
                        f"{src}:{hdr_lineno}: malformed PRIMCOORD atom count {hdr_line!r}."
                    ) from exc
                if idx + 1 + natoms >= n_lines:
                    raise VolumetricError(
                        f"{src}:{lineno}: PRIMCOORD declares {natoms} atoms, but file ended early."
                    )
                atoms = self._parse_atoms(
                    tokens_lines[idx + 2 : idx + 2 + natoms], src, "PRIMCOORD"
                )
                idx += 2 + natoms
                continue

            if kw == "ATOMS":
                idx += 1
                mol_atoms: list[GridAtom] = []
                while idx < n_lines:
                    a_lineno, a_line = tokens_lines[idx]
                    a_kw = a_line.split()[0].upper()
                    if a_kw.startswith("BEGIN_") or a_kw in (
                        "CRYSTAL",
                        "PRIMVEC",
                        "CONVVEC",
                        "PRIMCOORD",
                    ):
                        break
                    mol_atoms.append(self._parse_single_atom(a_line, src, a_lineno))
                    idx += 1
                if mol_atoms:
                    atoms = mol_atoms
                continue

            if upper.startswith("BEGIN_BLOCK_DATAGRID_3D"):
                idx += 1
                block_name = ""
                if idx < n_lines and not tokens_lines[idx][1].upper().startswith("BEGIN_DATAGRID_3D"):
                    block_name = tokens_lines[idx][1]
                    idx += 1
                while idx < n_lines:
                    g_lineno, g_line = tokens_lines[idx]
                    g_upper = g_line.upper()
                    if g_upper.startswith("END_BLOCK_DATAGRID_3D"):
                        idx += 1
                        break
                    if g_upper.startswith("BEGIN_DATAGRID_3D"):
                        grid_label = g_line[len("BEGIN_DATAGRID_3D") :].lstrip("_").strip()
                        if not grid_label:
                            grid_label = block_name or f"grid_{len(grids)}"
                        grid_tuple, idx = self._parse_datagrid_3d(
                            tokens_lines, idx + 1, src, grid_label
                        )
                        grids.append(grid_tuple)
                        continue
                    idx += 1
                continue

            if upper.startswith("BEGIN_DATAGRID_3D"):
                grid_label = line[len("BEGIN_DATAGRID_3D") :].lstrip("_").strip() or f"grid_{len(grids)}"
                grid_tuple, idx = self._parse_datagrid_3d(tokens_lines, idx + 1, src, grid_label)
                grids.append(grid_tuple)
                continue

            self.logger.debug("%s:%d: skipping unrecognized .xsf line: %s", src, lineno, line)
            idx += 1

        if not grids:
            raise VolumetricError(f"{src}: no BEGIN_DATAGRID_3D block found in .xsf file.")
        if grid_index >= len(grids):
            raise VolumetricError(
                f"{src}: requested grid_index={grid_index}, but file contains only {len(grids)} 3D datagrid(s)."
            )

        grid_name, shape, origin, span_vecs, values = grids[grid_index]
        data = XsfData(
            source=source,
            comments=comments,
            is_crystal=is_crystal,
            primvec_ang=primvec,
            convvec_ang=convvec,
            atoms=atoms,
            grid_shape=shape,
            origin_ang=origin,
            span_vectors_ang=span_vecs,
            values=values,
            grid_name=grid_name,
        )
        self.logger.info(
            "Parsed .xsf summary: crystal=%s, atoms=%d, grid=%dx%dx%d (%s), "
            "value_range=[%.4e, %.4e] (selected block %d/%d).",
            data.is_crystal,
            len(data.atoms),
            *data.grid_shape,
            data.grid_name,
            float(np.min(data.values)),
            float(np.max(data.values)),
            grid_index + 1,
            len(grids),
        )
        self._warn_if_boundary_clipped(data, src)
        return data

    def _warn_if_boundary_clipped(self, data: XsfData, src: str) -> None:
        """Emit a ``WARNING`` if any outer face of the 3D grid has significant field amplitude."""
        if self.boundary_warn_ratio <= 0.0 or data.values.size == 0:
            return
        abs_vals = np.abs(data.values)
        max_val = float(np.max(abs_vals))
        if max_val <= 0.0:
            return

        nx, ny, nz = data.grid_shape
        face_specs = (
            ("-x (ix=0)", float(np.max(abs_vals[0, :, :]))),
            (f"+x (ix={nx - 1})", float(np.max(abs_vals[-1, :, :]))),
            ("-y (iy=0)", float(np.max(abs_vals[:, 0, :]))),
            (f"+y (iy={ny - 1})", float(np.max(abs_vals[:, -1, :]))),
            ("-z (iz=0)", float(np.max(abs_vals[:, :, 0]))),
            (f"+z (iz={nz - 1})", float(np.max(abs_vals[:, :, -1]))),
        )
        hot = [
            f"{label}: {100.0 * face_max / max_val:.1f}%"
            for label, face_max in face_specs
            if face_max / max_val >= self.boundary_warn_ratio
        ]
        if hot:
            self.logger.warning(
                "%s: volumetric field reaches >= %.0f%% of max(|val|) on box boundary face(s) "
                "[%s] — an orbital lobe is likely clipped by the .xsf plot box. Re-plot in "
                "Wannier90 with a larger odd 'wannier_plot_supercell' (e.g. 3) or "
                "'wannier_plot_format = cube' to avoid truncation.",
                src,
                100.0 * self.boundary_warn_ratio,
                ", ".join(hot),
            )

    @staticmethod
    def _parse_matrix3x3(
        rows: list[tuple[int, str]],
        src: str,
        label: str,
    ) -> np.ndarray:
        mat = np.empty((3, 3), dtype=np.float64)
        for r_idx, (lineno, text) in enumerate(rows):
            toks = text.split()
            if len(toks) < 3:
                raise VolumetricError(
                    f"{src}:{lineno}: malformed {label} vector line {text!r}."
                )
            try:
                mat[r_idx, :] = [float(toks[0]), float(toks[1]), float(toks[2])]
            except ValueError as exc:
                raise VolumetricError(
                    f"{src}:{lineno}: invalid float in {label} line {text!r}."
                ) from exc
        return mat

    @classmethod
    def _parse_atoms(
        cls,
        rows: list[tuple[int, str]],
        src: str,
        label: str,
    ) -> list[GridAtom]:
        return [cls._parse_single_atom(text, src, lineno) for lineno, text in rows]

    @staticmethod
    def _parse_single_atom(line: str, src: str, lineno: int) -> GridAtom:
        toks = line.split()
        if len(toks) < 4:
            raise VolumetricError(f"{src}:{lineno}: malformed atom line {line!r}.")
        sym, z = element_to_atomic_number(toks[0])
        try:
            coords = np.array(
                [float(toks[1]), float(toks[2]), float(toks[3])],
                dtype=np.float64,
            )
        except ValueError as exc:
            raise VolumetricError(
                f"{src}:{lineno}: invalid atomic coordinates in {line!r}."
            ) from exc
        return GridAtom(symbol=sym, atomic_number=z, coords_ang=coords)

    def _parse_datagrid_3d(
        self,
        tokens_lines: list[tuple[int, str]],
        start_idx: int,
        src: str,
        grid_label: str,
    ) -> tuple[
        tuple[str, tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray],
        int,
    ]:
        n_lines = len(tokens_lines)
        if start_idx + 5 > n_lines:
            raise VolumetricError(f"{src}: truncated BEGIN_DATAGRID_3D header ({grid_label}).")

        dim_lineno, dim_line = tokens_lines[start_idx]
        try:
            nx, ny, nz = (int(tok) for tok in dim_line.split()[:3])
        except (ValueError, IndexError) as exc:
            raise VolumetricError(
                f"{src}:{dim_lineno}: malformed DATAGRID_3D dimensions {dim_line!r}."
            ) from exc
        if nx < 1 or ny < 1 or nz < 1:
            raise VolumetricError(
                f"{src}:{dim_lineno}: invalid DATAGRID_3D dimensions ({nx}, {ny}, {nz})."
            )

        orig_lineno, orig_line = tokens_lines[start_idx + 1]
        try:
            origin = np.array(
                [float(tok) for tok in orig_line.split()[:3]],
                dtype=np.float64,
            )
            if origin.size != 3:
                raise ValueError("expected 3 coordinates")
        except ValueError as exc:
            raise VolumetricError(
                f"{src}:{orig_lineno}: malformed DATAGRID_3D origin {orig_line!r}."
            ) from exc

        span_vecs = self._parse_matrix3x3(
            tokens_lines[start_idx + 2 : start_idx + 5], src, "DATAGRID_3D spanning"
        )

        data_chunks: list[str] = []
        idx = start_idx + 5
        found_end = False
        while idx < n_lines:
            _, cur = tokens_lines[idx]
            upper = cur.upper()
            if upper.startswith("END_DATAGRID_3D"):
                idx += 1
                found_end = True
                break
            if upper.startswith("END_BLOCK_DATAGRID_3D"):
                found_end = True
                break
            data_chunks.append(cur)
            idx += 1

        if not found_end:
            self.logger.warning(
                "%s: missing END_DATAGRID_3D terminator for block %r; parsing to EOF.",
                src,
                grid_label,
            )

        expected = nx * ny * nz
        raw_vals = np.fromstring(" ".join(data_chunks), dtype=np.float64, sep=" ")
        if raw_vals.size != expected:
            raise VolumetricError(
                f"{src}: DATAGRID_3D block {grid_label!r} contains {raw_vals.size} values, "
                f"expected {nx}*{ny}*{nz}={expected}."
            )

        # XCrySDen DATAGRID_3D uses Fortran (x-fastest, z-slowest) order.
        values = np.ascontiguousarray(raw_vals.reshape((nx, ny, nz), order="F"), dtype=np.float64)
        return (grid_label, (nx, ny, nz), origin, span_vecs, values), idx


class SupercellAtomExpander:
    """Replicate periodic crystal atoms to populate a volumetric bounding box (or keep primitive atoms)."""

    def __init__(
        self,
        *,
        verbosity: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = configure_logging(verbosity, logger=logger)

    def expand_to_box(
        self,
        xsf: XsfData,
        *,
        mode: AtomMode = "box",
        padding_ang: float = 0.0,
        dedup_tol_ang: float = 1e-4,
    ) -> list[GridAtom]:
        """Return atoms for the converted ``.cube`` file according to ``mode``.

        Args:
            xsf: Parsed :class:`XsfData`.
            mode:
                - ``"box"`` (default): for ``CRYSTAL`` files with ``PRIMVEC``,
                  replicates ``xsf.atoms`` over integer lattice translations
                  :math:`n_1\\mathbf{a}_1 + n_2\\mathbf{a}_2 + n_3\\mathbf{a}_3`
                  to include every periodic atom inside the ``DATAGRID_3D`` box
                  (expanded by ``padding_ang`` along each face normal). For non-crystal
                  files, returns ``xsf.atoms`` directly.
                - ``"prim"``: keeps ``xsf.atoms`` exactly as listed in ``.xsf``.
            padding_ang: Optional Cartesian padding (**Å**) outside the volumetric box
                faces when ``mode="box"`` (must be ``>= 0``).
            dedup_tol_ang: Distance tolerance (**Å**) for deduplicating coincident atoms.
        """
        if mode not in ("box", "prim"):
            raise VolumetricError(f"Invalid atom mode {mode!r}; expected 'box' or 'prim'.")
        if padding_ang < 0.0:
            raise VolumetricError(f"padding_ang must be >= 0.0 Ang, got {padding_ang}.")

        if mode == "prim" or not xsf.is_crystal or xsf.primvec_ang is None or not xsf.atoms:
            self.logger.info(
                "Using %d original atoms from .xsf (mode=%s, crystal=%s).",
                len(xsf.atoms),
                mode,
                xsf.is_crystal,
            )
            return list(xsf.atoms)

        cell = np.asarray(xsf.primvec_ang, dtype=np.float64)
        span = np.asarray(xsf.span_vectors_ang, dtype=np.float64)
        origin = np.asarray(xsf.origin_ang, dtype=np.float64)

        det_cell = float(np.linalg.det(cell))
        det_span = float(np.linalg.det(span))
        if abs(det_cell) < 1e-12 or abs(det_span) < 1e-12:
            self.logger.warning(
                "Singular lattice or datagrid spanning matrix; falling back to original %d atoms.",
                len(xsf.atoms),
            )
            return list(xsf.atoms)

        cell_inv = np.linalg.inv(cell)
        span_inv = np.linalg.inv(span)

        # Compute exact perpendicular height of the parallelepiped along each axis
        # so padding_ang corresponds to exact Cartesian distance outside each face.
        cross_areas = np.array(
            [
                np.linalg.norm(np.cross(span[1], span[2])),
                np.linalg.norm(np.cross(span[2], span[0])),
                np.linalg.norm(np.cross(span[0], span[1])),
            ],
            dtype=np.float64,
        )
        heights = abs(det_span) / np.maximum(cross_areas, 1e-12)
        box_tol = float(padding_ang) / heights + 1e-4

        # Find integer lattice translation bounds covering the padded volumetric box.
        corner_fracs = np.array(
            [
                [c0, c1, c2]
                for c0 in (-box_tol[0], 1.0 + box_tol[0])
                for c1 in (-box_tol[1], 1.0 + box_tol[1])
                for c2 in (-box_tol[2], 1.0 + box_tol[2])
            ],
            dtype=np.float64,
        )
        box_corners_cart = origin[np.newaxis, :] + corner_fracs @ span
        box_corners_cell = box_corners_cart @ cell_inv

        base_coords = np.asarray([a.coords_ang for a in xsf.atoms], dtype=np.float64)
        base_cell = base_coords @ cell_inv

        n_min = np.floor(np.min(box_corners_cell, axis=0) - np.max(base_cell, axis=0)).astype(int) - 1
        n_max = np.ceil(np.max(box_corners_cell, axis=0) - np.min(base_cell, axis=0)).astype(int) + 1

        g1, g2, g3 = np.meshgrid(
            np.arange(n_min[0], n_max[0] + 1, dtype=np.int64),
            np.arange(n_min[1], n_max[1] + 1, dtype=np.int64),
            np.arange(n_min[2], n_max[2] + 1, dtype=np.int64),
            indexing="ij",
        )
        shifts_int = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])  # (N_shift, 3)
        shifts_cart = shifts_int.astype(np.float64) @ cell  # (N_shift, 3)

        expanded: list[GridAtom] = []
        accepted_coords: list[np.ndarray] = []

        for atom in xsf.atoms:
            cand_cart = atom.coords_ang[np.newaxis, :] + shifts_cart  # (N_shift, 3)
            cand_box = (cand_cart - origin[np.newaxis, :]) @ span_inv
            inside = np.all(
                (cand_box >= -box_tol[np.newaxis, :])
                & (cand_box <= 1.0 + box_tol[np.newaxis, :]),
                axis=1,
            )
            for pos in cand_cart[inside]:
                if accepted_coords:
                    prev = np.asarray(accepted_coords, dtype=np.float64)
                    if np.any(np.linalg.norm(prev - pos[np.newaxis, :], axis=1) < dedup_tol_ang):
                        continue
                accepted_coords.append(pos)
                expanded.append(
                    GridAtom(
                        symbol=atom.symbol,
                        atomic_number=atom.atomic_number,
                        coords_ang=pos.copy(),
                        charge=atom.charge,
                    )
                )

        if not expanded:
            self.logger.warning(
                "No periodic atoms fell inside the volumetric box (padding=%.2f Ang); "
                "falling back to the %d original primitive atoms.",
                padding_ang,
                len(xsf.atoms),
            )
            return list(xsf.atoms)

        self.logger.info(
            "Expanded %d primitive atoms -> %d crystal atoms inside the volumetric box "
            "(padding=%.2f Ang, shift range=%s..%s).",
            len(xsf.atoms),
            len(expanded),
            padding_ang,
            n_min.tolist(),
            n_max.tolist(),
        )
        return expanded


class XsfToCubeConverter:
    """Convert parsed :class:`XsfData` into a :class:`CubeData` object ready for ``.cube`` export."""

    def __init__(
        self,
        *,
        atom_expander: SupercellAtomExpander | None = None,
        verbosity: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = configure_logging(verbosity, logger=logger)
        self.atom_expander = (
            atom_expander
            if atom_expander is not None
            else SupercellAtomExpander(verbosity=verbosity, logger=self.logger)
        )

    def convert(
        self,
        xsf: XsfData,
        *,
        atoms_mode: AtomMode = "box",
        padding_ang: float = 0.0,
        units: CubeUnits = "bohr",
        value_mode: ValueMode = "raw",
    ) -> CubeData:
        """Transform ``xsf`` into a :class:`CubeData` instance.

        Args:
            xsf: Parsed :class:`XsfData`.
            atoms_mode: ``"box"`` (fill volumetric box with periodic images) or ``"prim"``.
            padding_ang: Cartesian padding (**Å**) outside the box when ``atoms_mode="box"``.
            units: Target ``.cube`` coordinate units (``"bohr"`` default or ``"angstrom"``).
            value_mode: ``"raw"`` (preserve :math:`\\psi(\\mathbf{r})`) or ``"square"``
                (write :math:`|\\psi(\\mathbf{r})|^2`).
        """
        if units not in ("bohr", "angstrom"):
            raise VolumetricError(f"Invalid units {units!r}; expected 'bohr' or 'angstrom'.")
        if value_mode not in ("raw", "square"):
            raise VolumetricError(
                f"Invalid value_mode {value_mode!r}; expected 'raw' or 'square'."
            )

        atoms = self.atom_expander.expand_to_box(
            xsf,
            mode=atoms_mode,
            padding_ang=padding_ang,
        )
        step_vecs = xsf.step_vectors_ang
        values = (
            np.square(xsf.values)
            if value_mode == "square"
            else np.ascontiguousarray(xsf.values, dtype=np.float64)
        )

        src_name = xsf.source.name if xsf.source is not None else "xsf"
        comment1 = f"Converted from {src_name} by qm-wannier (xsf2cube)"
        extra = f" | field={value_mode} | atoms={atoms_mode} ({len(atoms)}) | units={units}"
        if xsf.comments:
            comment2 = f"{xsf.comments[0]}{extra}"
        else:
            comment2 = f"grid={xsf.grid_shape[0]}x{xsf.grid_shape[1]}x{xsf.grid_shape[2]} ({xsf.grid_name}){extra}"

        self.logger.debug(
            "Converted XSF -> CUBE: grid=%s, origin=%s Ang, step_norms=%s Ang, atoms=%d, value_mode=%s.",
            xsf.grid_shape,
            np.round(xsf.origin_ang, 5).tolist(),
            np.round(np.linalg.norm(step_vecs, axis=1), 5).tolist(),
            len(atoms),
            value_mode,
        )
        return CubeData(
            comment1=comment1,
            comment2=comment2,
            atoms=atoms,
            grid_shape=xsf.grid_shape,
            origin_ang=xsf.origin_ang.copy(),
            step_vectors_ang=step_vecs,
            values=values,
            units=units,
        )


class CubeWriter:
    """Writer for standard Gaussian ``.cube`` volumetric files."""

    def __init__(
        self,
        *,
        verbosity: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = configure_logging(verbosity, logger=logger)

    def write_file(self, cube: CubeData, path: str | Path) -> Path:
        """Write ``cube`` to ``path`` on disk, creating parent directories if needed."""
        out_path = Path(path)
        if out_path.parent and not out_path.parent.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            self.write_stream(cube, fh)
        self.logger.info(
            "Wrote Gaussian .cube file: %s (%dx%dx%d grid, %d atoms, units=%s).",
            out_path,
            *cube.grid_shape,
            len(cube.atoms),
            cube.units,
        )
        return out_path

    def write_stream(self, cube: CubeData, stream: TextIO) -> None:
        """Serialize ``cube`` in Gaussian ``.cube`` format to an open text stream."""
        if cube.units == "bohr":
            scale = ANG_TO_BOHR
            count_sign = 1
        elif cube.units == "angstrom":
            scale = 1.0
            count_sign = -1
        else:
            raise VolumetricError(
                f"Invalid CubeData units {cube.units!r}; expected 'bohr' or 'angstrom'."
            )

        nx, ny, nz = cube.grid_shape
        if cube.values.shape != (nx, ny, nz):
            raise VolumetricError(
                f"CubeData values shape {cube.values.shape} does not match grid_shape {cube.grid_shape}."
            )

        origin = cube.origin_ang * scale
        steps = cube.step_vectors_ang * scale

        # Header lines 1-2: comments
        stream.write(f"{cube.comment1.strip()}\n")
        stream.write(f"{cube.comment2.strip()}\n")

        # Header line 3: natoms and grid origin
        stream.write(
            f"{len(cube.atoms):5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n"
        )

        # Header lines 4-6: grid counts (sign encodes Bohr/Ang) and voxel step vectors
        for n_axis, vec in zip((nx, ny, nz), steps):
            stream.write(
                f"{count_sign * int(n_axis):5d}{vec[0]:12.6f}{vec[1]:12.6f}{vec[2]:12.6f}\n"
            )

        # Atomic coordinates: Z, charge, x, y, z
        for atom in cube.atoms:
            pos = atom.coords_ang * scale
            stream.write(
                f"{atom.atomic_number:5d}{atom.effective_charge:12.6f}"
                f"{pos[0]:12.6f}{pos[1]:12.6f}{pos[2]:12.6f}\n"
            )

        # Volumetric values in Gaussian C-order (x outer, y middle, z inner; 6 per line,
        # with a newline terminating every z-row).
        vals = np.ascontiguousarray(cube.values, dtype=np.float64)
        for ix in range(nx):
            for iy in range(ny):
                row = vals[ix, iy]
                lines_out: list[str] = []
                for start in range(0, nz, 6):
                    chunk = row[start : start + 6]
                    lines_out.append("".join(f"{val:13.5E}" for val in chunk) + "\n")
                stream.write("".join(lines_out))
