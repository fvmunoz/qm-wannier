"""Reciprocal-space symmetry reduction and unpacking for ``qm-wannier``.

Supports:
    - **Time-reversal symmetry (TRS)** (:math:`\\mathbf{k} \\leftrightarrow -\\mathbf{k}`),
      auto-detected directly from :class:`~qm_wannier.io.HRData`.
    - **Crystal point-group symmetries** detected automatically from crystal
      structure (:class:`~qm_wannier.io.WoutData`) via ``spglib`` and classified
      into:
        - ``easy`` (used for scalar reductions, logged at ``INFO``): symmorphic
          proper rotations (:math:`C_2, C_3, C_4, C_6`), mirror planes (:math:`m`),
          and inversion (:math:`I`), where any fractional translation is purely an
          origin shift (zero intrinsic screw/glide component).
        - ``complex`` (unused, logged at ``DEBUG``): non-symmorphic screw axes
          and glide planes, and rotoinversions (:math:`\\bar{3}, \\bar{4}, \\bar{6}`).

Public interface:
    Only :meth:`Symmetry.reduce_grid`, :meth:`Symmetry.unpack_scalar`, and
    :meth:`Symmetry.unpack_eigenvectors` are exposed as operational methods
    outside :class:`Symmetry`; individual symmetry packing/unpacking routines
    are encapsulated as private methods.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import spglib

from qm_wannier.io import HRData, WoutData, configure_logging

DEFAULT_TR_EIG_TOL: float = 1e-3
"""Default eigenvalue tolerance (in **eV**) for verifying :math:`E_n(\\mathbf{k}) = E_n(-\\mathbf{k})`."""

DEFAULT_TR_BASIS_TOL: float = 1e-3
"""Default Hamiltonian matrix tolerance (in **eV**) for Wannier-basis TRS covariance."""

DEFAULT_SYM_EIG_TOL: float = 5e-3
"""Default eigenvalue tolerance (in **eV**) for verifying crystal symmetries on ``HRData``."""

DEFAULT_SYMPREC: float = 1e-5
"""Default fractional tolerance passed to ``spglib.get_symmetry_dataset``."""

# Operation indices stored in Symmetry.full_to_op.
OP_IDENTITY: int = 0
OP_TIME_REVERSAL: int = 1

SymmetryKind = Literal[
    "identity",
    "inversion",
    "mirror",
    "rotation",
    "rotoinversion",
    "screw",
    "glide",
    "time_reversal",
    "composite",
]
SymmetryCategory = Literal["easy", "complex"]


class SymmetryError(Exception):
    """Raised on invalid symmetry reduction or unpacking requests."""


@dataclass(frozen=True)
class TRDetectionResult:
    """Diagnostic summary of time-reversal symmetry checks on an :class:`HRData` Hamiltonian."""

    has_tr_eigenvalues: bool
    max_eigenvalue_diff: float
    has_tr_basis: bool
    max_basis_diff: float
    basis_operator: np.ndarray | None = None


@dataclass(frozen=True)
class CrystalSymmetryOp:
    """Classified crystallographic space-group operation from ``spglib``.

    Attributes:
        index: 0-based index in ``spglib``'s operation list.
        kind: Operation classification (``"identity"``, ``"inversion"``,
            ``"mirror"``, ``"rotation"``, ``"rotoinversion"``, ``"screw"``, ``"glide"``).
        category: ``"easy"`` (eligible for reduction) or ``"complex"`` (unused).
        order: Finite rotation order (:math:`R^n = I`).
        rotation: Real-space fractional rotation matrix :math:`R` (int64, ``(3, 3)``).
        translation: Real-space fractional translation vector :math:`\\mathbf{t}` (``(3,)``).
        recip_matrix: Reciprocal-space fractional matrix :math:`M = R^{-T}` (int64, ``(3, 3)``)
            acting on column vectors :math:`\\mathbf{k}' = M \\mathbf{k}` (row vectors ``k @ M.T``).
        intrinsic_translation: Intrinsic screw/glide translation vector (``(3,)``);
            zero mod 1 for symmorphic operations.
        label: Human-readable short symbol (e.g. ``"C2"``, ``"m"``, ``"I"``, ``"2_1"``, ``"S4"``).
        verified_on_hr: ``True`` if verified on ``HRData``, ``False`` if broken on ``HRData``,
            ``None`` if not checked (e.g., ``complex`` or no ``HRData``).
        max_eigenvalue_diff: Max :math:`|E_n(M\\mathbf{k}) - E_n(\\mathbf{k})|` in **eV** when checked.
    """

    index: int
    kind: SymmetryKind
    category: SymmetryCategory
    order: int
    rotation: np.ndarray
    translation: np.ndarray
    recip_matrix: np.ndarray
    intrinsic_translation: np.ndarray
    label: str
    verified_on_hr: bool | None = None
    max_eigenvalue_diff: float | None = None


@dataclass(frozen=True)
class _ActiveOp:
    """Internal descriptor of an active reciprocal-space operation in ``reduce_grid``."""

    op_id: int
    kind: SymmetryKind
    label: str
    recip_matrix: np.ndarray  # (3, 3) int64 acting on column k: k' = M @ k
    includes_tr: bool


def _apply_spinor_tr_to_hoppings(
    hoppings: np.ndarray,
    spin_order: str | None,
) -> np.ndarray:
    """Compute :math:`U H(\\mathbf{R})^* U^\\dagger` in :math:`O(N_R N_w^2)` via spin-block slicing."""
    h_conj = hoppings.conj()
    out = np.empty_like(h_conj)
    if spin_order == "blocked":
        half = hoppings.shape[-1] // 2
        out[:, :half, :half] = h_conj[:, half:, half:]
        out[:, half:, half:] = h_conj[:, :half, :half]
        out[:, :half, half:] = -h_conj[:, half:, :half]
        out[:, half:, :half] = -h_conj[:, :half, half:]
    else:
        out[:, 0::2, 0::2] = h_conj[:, 1::2, 1::2]
        out[:, 1::2, 1::2] = h_conj[:, 0::2, 0::2]
        out[:, 0::2, 1::2] = -h_conj[:, 1::2, 0::2]
        out[:, 1::2, 0::2] = -h_conj[:, 0::2, 1::2]
    return out


def _apply_spinor_tr_to_eigenvectors(
    evecs: np.ndarray,
    spin_order: str | None,
) -> np.ndarray:
    """Compute :math:`U c^*` for :math:`U = I_{\\text{orb}} \\otimes i\\sigma_y` via spin-block slicing."""
    c_conj = evecs.conj()
    out = np.empty_like(c_conj)
    if spin_order == "blocked":
        half = evecs.shape[-2] // 2
        out[..., :half, :] = c_conj[..., half:, :]
        out[..., half:, :] = -c_conj[..., :half, :]
    else:
        out[..., 0::2, :] = c_conj[..., 1::2, :]
        out[..., 1::2, :] = -c_conj[..., 0::2, :]
    return out


def _eval_eigenvalues_small(hr: HRData, k_frac: np.ndarray) -> np.ndarray:
    """Lightweight eigenvalue evaluation at a small set of test k-points."""
    nw = hr.num_wann
    h_r_flat = np.ascontiguousarray(
        hr.weighted_hoppings.reshape(hr.nrpts, nw * nw),
        dtype=np.complex128,
    )
    angles = 2.0 * np.pi * (k_frac @ hr.r_vectors.T)
    phases = np.empty(angles.shape, dtype=np.complex128)
    np.cos(angles, out=phases.real)
    np.sin(angles, out=phases.imag)
    h_k = (phases @ h_r_flat).reshape(k_frac.shape[0], nw, nw)
    h_k = 0.5 * (h_k + h_k.conj().swapaxes(-1, -2))
    return np.linalg.eigvalsh(h_k)


def detect_time_reversal(
    hr: HRData,
    *,
    tol: float = DEFAULT_TR_EIG_TOL,
    basis_tol: float = DEFAULT_TR_BASIS_TOL,
    n_test: int = 8,
    seed: int = 12345,
    logger: logging.Logger | None = None,
) -> TRDetectionResult:
    """Detect whether ``hr`` satisfies time-reversal symmetry (eigenvalue & basis levels)."""
    if hr.nrpts == 0 or hr.num_wann == 0:
        return TRDetectionResult(
            has_tr_eigenvalues=False,
            max_eigenvalue_diff=float("inf"),
            has_tr_basis=False,
            max_basis_diff=float("inf"),
            basis_operator=None,
        )

    rng = np.random.default_rng(seed)
    k_test = rng.uniform(0.07, 0.43, size=(n_test, 3))
    e_pos = _eval_eigenvalues_small(hr, k_test)
    e_neg = _eval_eigenvalues_small(hr, -k_test)
    max_eig_diff = float(np.max(np.abs(e_pos - e_neg)))
    has_tr_eig = bool(np.isfinite(max_eig_diff) and max_eig_diff <= tol)

    if hr.spinors:
        if hr.num_wann % 2 != 0:
            raise SymmetryError(
                f"Spinor time-reversal check requires even num_wann, got {hr.num_wann}."
            )
        h_tr = _apply_spinor_tr_to_hoppings(hr.hoppings, hr.spin_order)
        max_basis_diff = float(np.max(np.abs(h_tr - hr.hoppings)))
        has_tr_basis = bool(np.isfinite(max_basis_diff) and max_basis_diff <= basis_tol)
    else:
        max_basis_diff = float(np.max(np.abs(hr.hoppings.imag)))
        has_tr_basis = bool(np.isfinite(max_basis_diff) and max_basis_diff <= basis_tol)

    if logger is not None:
        logger.info(
            "Time-reversal symmetry check: detected=%s (max|E(k)-E(-k)|=%.3e eV, tol=%.1e eV), "
            "basis_covariant=%s (max_basis_diff=%.3e eV, spinors=%s).",
            has_tr_eig,
            max_eig_diff,
            tol,
            has_tr_basis,
            max_basis_diff,
            hr.spinors,
        )

    return TRDetectionResult(
        has_tr_eigenvalues=has_tr_eig,
        max_eigenvalue_diff=max_eig_diff,
        has_tr_basis=has_tr_basis,
        max_basis_diff=max_basis_diff,
        basis_operator=None,
    )


def _wf_selection_is_spin_paired(
    wf_indices_0based: Sequence[int],
    num_wann: int,
    spin_order: str | None,
) -> bool:
    """Return ``True`` if every selected spinor orbital includes its opposite-spin partner."""
    idx_set = set(int(i) for i in wf_indices_0based)
    n_orb = num_wann // 2
    if spin_order == "blocked":
        for i in idx_set:
            partner = i + n_orb if i < n_orb else i - n_orb
            if partner not in idx_set:
                return False
        return True
    for i in idx_set:
        partner = i + 1 if (i % 2 == 0) else i - 1
        if partner not in idx_set:
            return False
    return True


def _matrix_order(rot: np.ndarray, *, max_order: int = 6) -> int:
    """Return the smallest positive integer ``n`` such that ``rot^n == I``."""
    eye = np.eye(3, dtype=np.int64)
    cur = eye.copy()
    for n in range(1, max_order + 1):
        cur = cur @ rot
        if np.array_equal(cur, eye):
            return n
    return max_order


def _wrap_frac_tol(vec: np.ndarray, tol: float = 1e-4) -> bool:
    """Return ``True`` if every component of ``vec`` is an integer within ``tol``."""
    diff = np.abs(vec - np.rint(vec))
    return bool(np.all(diff <= tol))


class Symmetry:
    """Reciprocal-space k-grid symmetry reducer and regular-mesh unpacker.

    Automatically detects:
        1. Time-reversal symmetry from ``hr`` (controlled by ``tr_symm``).
        2. Crystal symmetries from ``wout`` via ``spglib`` (controlled by
           ``use_sym``), classifying operations into ``easy`` (symmorphic
           rotations, mirrors, inversion — logged at ``INFO``) and ``complex``
           (non-symmorphic screw/glide ops and rotoinversions — unused, logged
           at ``DEBUG``).

    Public operational methods:
        - :meth:`reduce_grid`
        - :meth:`unpack_scalar`
        - :meth:`unpack_eigenvectors`
        - :meth:`reduce_points`
        - :meth:`unpack_points`
    """

    def __init__(
        self,
        hr: HRData | None = None,
        *,
        wout: WoutData | None = None,
        tr_symm: bool | None = None,
        use_sym: bool = True,
        tol: float = DEFAULT_TR_EIG_TOL,
        basis_tol: float = DEFAULT_TR_BASIS_TOL,
        sym_tol: float = DEFAULT_SYM_EIG_TOL,
        symprec: float = DEFAULT_SYMPREC,
        verbosity: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.hr = hr
        self.wout = wout
        self.tr_symm_requested: bool | None = tr_symm
        self.use_sym_requested: bool = bool(use_sym)
        self.tol = float(tol)
        self.basis_tol = float(basis_tol)
        self.sym_tol = float(sym_tol)
        self.symprec = float(symprec)
        self.logger = configure_logging(verbosity, logger=logger)

        self.tr_info: TRDetectionResult | None = None
        self.spacegroup_international: str | None = None
        self.spacegroup_number: int | None = None
        self.crystal_ops: list[CrystalSymmetryOp] = []
        self.easy_crystal_ops: list[CrystalSymmetryOp] = []
        self.complex_crystal_ops: list[CrystalSymmetryOp] = []

        self.use_tr: bool = self._init_time_reversal(hr, tr_symm)
        self.use_sym: bool = self._init_crystal_symmetries(wout, hr, use_sym)

        # Populated by reduce_grid()
        self.grid: tuple[int, int, int] | None = None
        self.active_tr: bool = False
        self.active_crystal_sym: bool = False
        self._active_ops: list[_ActiveOp] = []
        self.k1_1d: np.ndarray | None = None
        self.k2_1d: np.ndarray | None = None
        self.k3_1d: np.ndarray | None = None
        self.k_ibz_frac: np.ndarray | None = None
        self.full_to_ibz: np.ndarray | None = None
        self.full_to_op: np.ndarray | None = None
        self.ibz_weights: np.ndarray | None = None

        # Populated by reduce_points() (e.g., 2D q-planes, BZ-masked grids)
        self._pt_shape: tuple[int, ...] | None = None
        self._pt_active_idx: np.ndarray | None = None
        self._pt_active_to_ibz: np.ndarray | None = None
        self._pt_n_ibz: int = 0

    # ------------------------------------------------------------------
    # Private detection & classification methods
    # ------------------------------------------------------------------

    def _init_time_reversal(self, hr: HRData | None, tr_symm: bool | None) -> bool:
        """Resolve effective TRS flag (Option A: auto-detect, fallback to False)."""
        if tr_symm is False:
            self.logger.info("Time-reversal symmetry explicitly disabled (--no-tr-symm).")
            return False

        if hr is None:
            if tr_symm is True:
                self.logger.info(
                    "Time-reversal symmetry enabled explicitly without HRData verification."
                )
                return True
            self.logger.info(
                "No HRData provided for time-reversal auto-detection; "
                "falling back to full k-grid (no TRS)."
            )
            return False

        try:
            self.tr_info = detect_time_reversal(
                hr,
                tol=self.tol,
                basis_tol=self.basis_tol,
                logger=self.logger,
            )
        except Exception as exc:
            self.logger.warning(
                "Unable to auto-detect time-reversal symmetry (%s); "
                "falling back to --no-tr-symm.",
                exc,
            )
            self.tr_info = None

        if tr_symm is True:
            if self.tr_info is not None and not self.tr_info.has_tr_eigenvalues:
                self.logger.warning(
                    "Time-reversal symmetry was forced (--tr-symm), but the Hamiltonian "
                    "shows max|E(k) - E(-k)| = %.3e eV (exceeds tolerance %.1e eV). "
                    "Results may be inaccurate for a magnetic / TRS-breaking system.",
                    self.tr_info.max_eigenvalue_diff,
                    self.tol,
                )
            return True

        detected = bool(self.tr_info is not None and self.tr_info.has_tr_eigenvalues)
        if not detected and self.tr_info is not None:
            self.logger.info(
                "Time-reversal symmetry not detected (max|E(k)-E(-k)|=%.3e eV > %.1e eV); "
                "falling back to --no-tr-symm.",
                self.tr_info.max_eigenvalue_diff,
                self.tol,
            )
        return detected

    def _classify_crystal_op(
        self,
        index: int,
        rot: np.ndarray,
        trans: np.ndarray,
    ) -> CrystalSymmetryOp:
        """Classify a single ``spglib`` space-group operation as ``easy`` or ``complex``."""
        r_int = np.asarray(rot, dtype=np.int64)
        t_vec = np.asarray(trans, dtype=np.float64)
        det = int(round(float(np.linalg.det(r_int))))
        trace = int(np.trace(r_int))
        order = _matrix_order(r_int)
        recip_mat = np.rint(np.linalg.inv(r_int).T).astype(np.int64)

        # Compute exact intrinsic screw/glide translation along the invariant subspace:
        # t_intrinsic = (1 / order) * (sum_{p=0}^{order-1} R^p) @ t.
        # Pure origin-shift translations (e.g., mirror at y = 1/4) satisfy t_intrinsic == 0 (mod 1).
        r_sum = np.zeros((3, 3), dtype=np.float64)
        r_pow = np.eye(3, dtype=np.float64)
        for _ in range(order):
            r_sum += r_pow
            r_pow = r_pow @ r_int
        t_intrinsic = (r_sum @ t_vec) / float(order)
        is_symmorphic = _wrap_frac_tol(t_intrinsic)

        if det == 1 and trace == 3:
            return CrystalSymmetryOp(
                index=index,
                kind="identity",
                category="easy",
                order=1,
                rotation=r_int,
                translation=t_vec,
                recip_matrix=recip_mat,
                intrinsic_translation=t_intrinsic,
                label="E",
            )

        if det == -1 and trace == -3:
            return CrystalSymmetryOp(
                index=index,
                kind="inversion",
                category="easy",
                order=2,
                rotation=r_int,
                translation=t_vec,
                recip_matrix=recip_mat,
                intrinsic_translation=t_intrinsic,
                label="I",
            )

        if det == -1 and trace == 1 and order == 2:
            if is_symmorphic:
                return CrystalSymmetryOp(
                    index=index,
                    kind="mirror",
                    category="easy",
                    order=2,
                    rotation=r_int,
                    translation=t_vec,
                    recip_matrix=recip_mat,
                    intrinsic_translation=t_intrinsic,
                    label="m",
                )
            return CrystalSymmetryOp(
                index=index,
                kind="glide",
                category="complex",
                order=2,
                rotation=r_int,
                translation=t_vec,
                recip_matrix=recip_mat,
                intrinsic_translation=t_intrinsic,
                label="glide",
            )

        if det == 1:
            if is_symmorphic:
                return CrystalSymmetryOp(
                    index=index,
                    kind="rotation",
                    category="easy",
                    order=order,
                    rotation=r_int,
                    translation=t_vec,
                    recip_matrix=recip_mat,
                    intrinsic_translation=t_intrinsic,
                    label=f"C{order}",
                )
            return CrystalSymmetryOp(
                index=index,
                kind="screw",
                category="complex",
                order=order,
                rotation=r_int,
                translation=t_vec,
                recip_matrix=recip_mat,
                intrinsic_translation=t_intrinsic,
                label=f"screw({order})",
            )

        # Remaining improper operations (det == -1, trace in {-2, -1, 0}): rotoinversions (-3, -4, -6).
        roto_order = {0: 3, -1: 4, -2: 6}.get(trace, order)
        return CrystalSymmetryOp(
            index=index,
            kind="rotoinversion",
            category="complex",
            order=order,
            rotation=r_int,
            translation=t_vec,
            recip_matrix=recip_mat,
            intrinsic_translation=t_intrinsic,
            label=f"S{roto_order}/-{roto_order}",
        )

    def _verify_crystal_op_on_hr(
        self,
        op: CrystalSymmetryOp,
        hr: HRData,
        k_test: np.ndarray,
        e_ref: np.ndarray,
    ) -> CrystalSymmetryOp:
        """Verify that ``E_n(M k) == E_n(k)`` on ``hr`` within ``self.sym_tol``."""
        k_rot = k_test @ op.recip_matrix.T
        e_rot = _eval_eigenvalues_small(hr, k_rot)
        max_diff = float(np.max(np.abs(e_rot - e_ref)))
        ok = bool(np.isfinite(max_diff) and max_diff <= self.sym_tol)
        return CrystalSymmetryOp(
            index=op.index,
            kind=op.kind,
            category=op.category,
            order=op.order,
            rotation=op.rotation,
            translation=op.translation,
            recip_matrix=op.recip_matrix,
            intrinsic_translation=op.intrinsic_translation,
            label=op.label,
            verified_on_hr=ok,
            max_eigenvalue_diff=max_diff,
        )

    def _init_crystal_symmetries(
        self,
        wout: WoutData | None,
        hr: HRData | None,
        use_sym: bool,
    ) -> bool:
        """Detect and classify crystal symmetries via ``spglib``."""
        if not use_sym:
            self.logger.info(
                "Crystal symmetries explicitly disabled (--no-sym); "
                "time-reversal symmetry remains controlled independently (use_tr=%s).",
                self.use_tr,
            )
            return False

        if wout is None or wout.lattice_vectors is None or not wout.atoms:
            self.logger.info(
                "Crystal structure (.wout lattice/atoms) unavailable; "
                "skipping crystal symmetry detection."
            )
            return False

        cell = np.asarray(wout.lattice_vectors, dtype=np.float64)
        positions = np.asarray([atom.frac_coords for atom in wout.atoms], dtype=np.float64)
        species_map: dict[str, int] = {}
        numbers: list[int] = []
        for atom in wout.atoms:
            if atom.symbol not in species_map:
                species_map[atom.symbol] = len(species_map) + 1
            numbers.append(species_map[atom.symbol])

        try:
            dataset = spglib.get_symmetry_dataset((cell, positions, numbers), symprec=self.symprec)
        except Exception as exc:
            self.logger.warning(
                "spglib symmetry detection failed (%s); continuing without crystal symmetries.",
                exc,
            )
            return False

        if dataset is None:
            self.logger.warning(
                "spglib returned no symmetry dataset; continuing without crystal symmetries."
            )
            return False

        self.spacegroup_international = str(dataset.international)
        self.spacegroup_number = int(dataset.number)

        k_test: np.ndarray | None = None
        e_ref: np.ndarray | None = None
        if hr is not None and hr.nrpts > 0 and hr.num_wann > 0:
            rng = np.random.default_rng(54321)
            k_test = rng.uniform(0.07, 0.43, size=(8, 3))
            e_ref = _eval_eigenvalues_small(hr, k_test)

        all_ops: list[CrystalSymmetryOp] = []
        easy_ops: list[CrystalSymmetryOp] = []
        complex_ops: list[CrystalSymmetryOp] = []

        for idx, (rot, trans) in enumerate(zip(dataset.rotations, dataset.translations)):
            op = self._classify_crystal_op(idx, rot, trans)
            if op.kind == "identity":
                all_ops.append(op)
                continue

            if op.category == "complex":
                all_ops.append(op)
                complex_ops.append(op)
                self.logger.debug(
                    "Unused complex crystal symmetry #%d: %s (%s), t=%s, t_intrinsic=%s, R=%s",
                    op.index,
                    op.label,
                    op.kind,
                    np.round(op.translation, 4).tolist(),
                    np.round(op.intrinsic_translation, 4).tolist(),
                    op.rotation.tolist(),
                )
                continue

            # Verify easy crystal operation against HRData if available.
            if hr is not None and k_test is not None and e_ref is not None:
                op = self._verify_crystal_op_on_hr(op, hr, k_test, e_ref)
                all_ops.append(op)
                if op.verified_on_hr is False:
                    self.logger.warning(
                        "Crystal symmetry #%d (%s, %s) from spglib is broken by _hr.dat "
                        "(max|E(M k) - E(k)|=%.3e eV > tol=%.1e eV); ignoring this operation.",
                        op.index,
                        op.label,
                        op.kind,
                        op.max_eigenvalue_diff,
                        self.sym_tol,
                    )
                    continue
            else:
                all_ops.append(op)

            easy_ops.append(op)
            diff_str = (
                f", max|dE|={op.max_eigenvalue_diff:.3e} eV"
                if op.max_eigenvalue_diff is not None
                else ""
            )
            self.logger.info(
                "Using easy crystal symmetry #%d: %s (%s), R_recip=%s%s",
                op.index,
                op.label,
                op.kind,
                op.recip_matrix.tolist(),
                diff_str,
            )

        self.crystal_ops = all_ops
        self.easy_crystal_ops = easy_ops
        self.complex_crystal_ops = complex_ops

        self.logger.info(
            "spglib spacegroup: %s (#%d) — %d total ops: %d easy (used), %d complex (unused; -vv to list).",
            self.spacegroup_international,
            self.spacegroup_number,
            len(all_ops),
            len(easy_ops),
            len(complex_ops),
        )
        return len(easy_ops) > 0

    # ------------------------------------------------------------------
    # Private capability, commensurability, and per-symmetry pack methods
    # ------------------------------------------------------------------

    def _can_use_tr(
        self,
        *,
        need_weights: bool,
        keep_eigenvectors: bool,
        spinors: bool,
        wf_indices_0based: Sequence[int] | None,
    ) -> tuple[bool, str | None]:
        """Determine whether TRS reduction is physically safe for requested observables."""
        if not self.use_tr:
            return False, None
        if not need_weights and not keep_eigenvectors:
            return True, None

        if self.tr_info is not None and not self.tr_info.has_tr_basis:
            kind = "spinor" if spinors else "non-spinor"
            return (
                False,
                f"Time-reversal symmetry applies to eigenvalues, but the {kind} Wannier basis "
                f"is not T-covariant (max_basis_diff={self.tr_info.max_basis_diff:.3e} eV). "
                "Falling back to the full 3D k-grid to keep --wf weights / eigenvectors exact.",
            )

        if spinors and need_weights and not keep_eigenvectors:
            if (
                self.hr is not None
                and wf_indices_0based is not None
                and not _wf_selection_is_spin_paired(
                    wf_indices_0based, self.hr.num_wann, self.hr.spin_order
                )
            ):
                return (
                    False,
                    "Selected --wf indices are not spin-paired under spinor time-reversal "
                    "(up <-> down); falling back to the full 3D k-grid so spin-resolved "
                    "orbital weights remain exact.",
                )

        return True, None

    def _can_use_crystal_sym(
        self,
        *,
        need_weights: bool,
        keep_eigenvectors: bool,
    ) -> tuple[bool, str | None]:
        """Determine whether crystal point-group symmetries are valid for requested observables."""
        if not self.use_sym or not self.easy_crystal_ops:
            return False, None
        if need_weights or keep_eigenvectors:
            return (
                False,
                "Crystal point-group symmetries permute atoms and rotate local Wannier orbitals; "
                "skipping crystal symmetries for --wf / keep_eigenvectors=True (keeping TRS if safe).",
            )
        return True, None

    @staticmethod
    def _is_grid_compatible(recip_matrix: np.ndarray, grid: tuple[int, int, int]) -> bool:
        """Return ``True`` iff integer matrix ``M`` maps the discrete ``(nx, ny, nz)`` mesh onto itself."""
        dims = np.asarray(grid, dtype=np.int64)
        for a in range(3):
            for b in range(3):
                m_ab = int(recip_matrix[a, b])
                if m_ab != 0 and (m_ab * int(dims[a])) % int(dims[b]) != 0:
                    return False
        return True

    @staticmethod
    def _apply_matrix_to_grid_indices(
        ix: np.ndarray,
        iy: np.ndarray,
        iz: np.ndarray,
        grid: tuple[int, int, int],
        recip_matrix: np.ndarray,
    ) -> np.ndarray:
        """Map integer grid coordinates ``(ix, iy, iz)`` under ``M`` to flat target indices."""
        nx, ny, nz = grid
        dims = (nx, ny, nz)
        coords = (ix, iy, iz)
        out_coords: list[np.ndarray] = []
        for a in range(3):
            acc = np.zeros_like(ix)
            n_a = dims[a]
            for b in range(3):
                m_ab = int(recip_matrix[a, b])
                if m_ab != 0:
                    scale = (m_ab * n_a) // dims[b]
                    acc = acc + scale * coords[b]
            out_coords.append(acc % n_a)
        return ((out_coords[0] * ny + out_coords[1]) * nz + out_coords[2]).ravel()

    def _pack_time_reversal(
        self,
        ix: np.ndarray,
        iy: np.ndarray,
        iz: np.ndarray,
        grid: tuple[int, int, int],
    ) -> np.ndarray:
        """Pack action of time-reversal ``k -> -k (mod 1)`` onto flat grid indices."""
        nx, ny, nz = grid
        return ((((-ix) % nx) * ny + ((-iy) % ny)) * nz + ((-iz) % nz)).ravel()

    def _pack_inversion(
        self,
        ix: np.ndarray,
        iy: np.ndarray,
        iz: np.ndarray,
        grid: tuple[int, int, int],
    ) -> np.ndarray:
        """Pack action of spatial inversion ``k -> -k (mod 1)`` onto flat grid indices."""
        nx, ny, nz = grid
        return ((((-ix) % nx) * ny + ((-iy) % ny)) * nz + ((-iz) % nz)).ravel()

    def _pack_mirror(
        self,
        ix: np.ndarray,
        iy: np.ndarray,
        iz: np.ndarray,
        grid: tuple[int, int, int],
        recip_matrix: np.ndarray,
    ) -> np.ndarray:
        """Pack action of a symmorphic mirror plane ``k -> M k (mod 1)`` onto flat grid indices."""
        return self._apply_matrix_to_grid_indices(ix, iy, iz, grid, recip_matrix)

    def _pack_rotation(
        self,
        ix: np.ndarray,
        iy: np.ndarray,
        iz: np.ndarray,
        grid: tuple[int, int, int],
        recip_matrix: np.ndarray,
    ) -> np.ndarray:
        """Pack action of a symmorphic proper rotation ``k -> M k (mod 1)`` onto flat grid indices."""
        return self._apply_matrix_to_grid_indices(ix, iy, iz, grid, recip_matrix)

    def _pack_op(
        self,
        op: _ActiveOp,
        ix: np.ndarray,
        iy: np.ndarray,
        iz: np.ndarray,
        grid: tuple[int, int, int],
    ) -> np.ndarray:
        """Dispatch grid packing for a single active operation to its type-specific private method."""
        if op.kind == "identity":
            nx, ny, nz = grid
            return ((ix * ny + iy) * nz + iz).ravel()
        if op.kind == "time_reversal":
            return self._pack_time_reversal(ix, iy, iz, grid)
        if op.kind == "inversion":
            return self._pack_inversion(ix, iy, iz, grid)
        if op.kind == "mirror":
            return self._pack_mirror(ix, iy, iz, grid, op.recip_matrix)
        if op.kind == "rotation":
            return self._pack_rotation(ix, iy, iz, grid, op.recip_matrix)
        return self._apply_matrix_to_grid_indices(ix, iy, iz, grid, op.recip_matrix)

    def _build_closed_active_ops(
        self,
        grid: tuple[int, int, int],
        *,
        eff_tr: bool,
        eff_sym: bool,
    ) -> list[_ActiveOp]:
        """Build the closed finite group of grid-compatible active operations."""
        eye = np.eye(3, dtype=np.int64)
        neg_eye = -eye

        ops_by_key: dict[tuple[int, ...], _ActiveOp] = {
            tuple(eye.ravel().tolist()): _ActiveOp(
                op_id=OP_IDENTITY,
                kind="identity",
                label="E",
                recip_matrix=eye,
                includes_tr=False,
            )
        }
        ordered_ops: list[_ActiveOp] = [ops_by_key[tuple(eye.ravel().tolist())]]

        # Add TRS first (op_id=1) when active so OP_TIME_REVERSAL stays canonical.
        if eff_tr:
            tr_key = tuple(neg_eye.ravel().tolist())
            tr_op = _ActiveOp(
                op_id=OP_TIME_REVERSAL,
                kind="time_reversal",
                label="TR",
                recip_matrix=neg_eye,
                includes_tr=True,
            )
            ops_by_key[tr_key] = tr_op
            ordered_ops.append(tr_op)

        if eff_sym:
            for cop in self.easy_crystal_ops:
                if not self._is_grid_compatible(cop.recip_matrix, grid):
                    self.logger.warning(
                        "Easy crystal symmetry #%d (%s, %s, R_recip=%s) is incompatible with "
                        "anisotropic k-grid %s — skipping this operation. Use a symmetry-compatible "
                        "grid (e.g. equal divisions along symmetry-equivalent axes) if this was unintended.",
                        cop.index,
                        cop.label,
                        cop.kind,
                        cop.recip_matrix.tolist(),
                        grid,
                    )
                    continue

                key = tuple(cop.recip_matrix.ravel().tolist())
                if key not in ops_by_key:
                    new_op = _ActiveOp(
                        op_id=len(ordered_ops),
                        kind=cop.kind,
                        label=cop.label,
                        recip_matrix=cop.recip_matrix,
                        includes_tr=False,
                    )
                    ops_by_key[key] = new_op
                    ordered_ops.append(new_op)

        # Close under matrix multiplication so orbits form an exact equivalence partition.
        idx = 0
        while idx < len(ordered_ops):
            op_a = ordered_ops[idx]
            for op_b in list(ordered_ops):
                prod = op_a.recip_matrix @ op_b.recip_matrix
                key = tuple(prod.ravel().tolist())
                if key not in ops_by_key and self._is_grid_compatible(prod, grid):
                    comp = _ActiveOp(
                        op_id=len(ordered_ops),
                        kind="composite",
                        label=f"{op_a.label}*{op_b.label}",
                        recip_matrix=prod,
                        includes_tr=(op_a.includes_tr ^ op_b.includes_tr),
                    )
                    ops_by_key[key] = comp
                    ordered_ops.append(comp)
            idx += 1

        return ordered_ops

    # ------------------------------------------------------------------
    # Private per-symmetry unpack methods
    # ------------------------------------------------------------------

    def _unpack_scalar_identity(
        self,
        arr_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        out[mask] = arr_ibz[self.full_to_ibz[mask]]

    def _unpack_scalar_time_reversal(
        self,
        arr_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        out[mask] = arr_ibz[self.full_to_ibz[mask]]

    def _unpack_scalar_inversion(
        self,
        arr_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        out[mask] = arr_ibz[self.full_to_ibz[mask]]

    def _unpack_scalar_mirror(
        self,
        arr_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        out[mask] = arr_ibz[self.full_to_ibz[mask]]

    def _unpack_scalar_rotation(
        self,
        arr_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        out[mask] = arr_ibz[self.full_to_ibz[mask]]

    def _unpack_scalar_op(
        self,
        op: _ActiveOp,
        arr_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        """Dispatch scalar unpacking for one active operation to its private handler."""
        if op.kind == "identity":
            self._unpack_scalar_identity(arr_ibz, out, mask)
        elif op.kind == "time_reversal":
            self._unpack_scalar_time_reversal(arr_ibz, out, mask)
        elif op.kind == "inversion":
            self._unpack_scalar_inversion(arr_ibz, out, mask)
        elif op.kind == "mirror":
            self._unpack_scalar_mirror(arr_ibz, out, mask)
        elif op.kind == "rotation":
            self._unpack_scalar_rotation(arr_ibz, out, mask)
        else:
            assert self.full_to_ibz is not None
            out[mask] = arr_ibz[self.full_to_ibz[mask]]

    def _unpack_eigenvectors_identity(
        self,
        evecs_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        out[mask] = evecs_ibz[self.full_to_ibz[mask]]

    def _unpack_eigenvectors_time_reversal(
        self,
        evecs_ibz: np.ndarray,
        out: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        assert self.full_to_ibz is not None
        gathered = evecs_ibz[self.full_to_ibz[mask]]
        if self.hr is not None and self.hr.spinors:
            out[mask] = _apply_spinor_tr_to_eigenvectors(gathered, self.hr.spin_order)
        else:
            out[mask] = gathered.conj()

    def _require_reduced_grid(self, arr: np.ndarray, *, name: str) -> None:
        if self.grid is None or self.full_to_ibz is None or self.full_to_op is None:
            raise SymmetryError("Symmetry.reduce_grid() must be called before unpacking.")
        if arr.ndim < 1 or arr.shape[0] != self.n_ibz:
            raise SymmetryError(
                f"{name} leading dimension {arr.shape[0] if arr.ndim >= 1 else None} "
                f"does not match n_ibz={self.n_ibz}."
            )

    # ------------------------------------------------------------------
    # Public properties & public packing/unpacking methods
    # ------------------------------------------------------------------

    @property
    def n_full(self) -> int:
        """Total number of k-points on the full regular 3D mesh."""
        if self.grid is None:
            return 0
        return self.grid[0] * self.grid[1] * self.grid[2]

    @property
    def n_ibz(self) -> int:
        """Number of irreducible k-points currently mapped by :meth:`reduce_grid`."""
        return 0 if self.k_ibz_frac is None else int(self.k_ibz_frac.shape[0])

    @property
    def reduction_factor(self) -> float:
        """Ratio ``n_full / n_ibz`` (>= 1.0)."""
        if self.n_ibz == 0:
            return 1.0
        return float(self.n_full) / float(self.n_ibz)

    def reduce_grid(
        self,
        grid: tuple[int, int, int],
        *,
        apply_tr: bool | None = None,
        apply_sym: bool | None = None,
        need_weights: bool = False,
        keep_eigenvectors: bool = False,
        wf_indices_0based: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Generate the periodic 3D grid and reduce it to irreducible k-points.

        Applies all active symmetries (easy crystal symmetries + time-reversal)
        internally via per-symmetry packing helpers, validates observable
        compatibility (e.g. skipping crystal symmetries for ``--wf`` /
        ``keep_eigenvectors=True``), and stores the internal IBZ mapping.

        Returns:
            Array ``k_ibz_frac`` of shape ``(N_ibz, 3)`` with fractional
            coordinates of the unique irreducible k-points.
        """
        if len(grid) != 3:
            raise SymmetryError(f"grid must be a 3-tuple (nx, ny, nz), got {grid!r}.")
        nx, ny, nz = (int(grid[0]), int(grid[1]), int(grid[2]))
        if nx < 1 or ny < 1 or nz < 1:
            raise SymmetryError(f"grid dimensions must be positive, got {(nx, ny, nz)}.")

        if apply_tr is None:
            spinors = self.hr.spinors if self.hr is not None else False
            eff_tr, tr_warn = self._can_use_tr(
                need_weights=need_weights,
                keep_eigenvectors=keep_eigenvectors,
                spinors=spinors,
                wf_indices_0based=wf_indices_0based,
            )
            if tr_warn is not None:
                self.logger.warning("%s", tr_warn)
        else:
            eff_tr = bool(apply_tr)

        if apply_sym is None:
            eff_sym, sym_warn = self._can_use_crystal_sym(
                need_weights=need_weights,
                keep_eigenvectors=keep_eigenvectors,
            )
            if sym_warn is not None:
                self.logger.info("%s", sym_warn)
        else:
            eff_sym = bool(apply_sym) and bool(self.easy_crystal_ops)

        self.grid = (nx, ny, nz)
        k1_1d = np.linspace(0.0, 1.0, nx, endpoint=False, dtype=np.float64)
        k2_1d = np.linspace(0.0, 1.0, ny, endpoint=False, dtype=np.float64)
        k3_1d = np.linspace(0.0, 1.0, nz, endpoint=False, dtype=np.float64)
        self.k1_1d = k1_1d
        self.k2_1d = k2_1d
        self.k3_1d = k3_1d

        g1, g2, g3 = np.meshgrid(k1_1d, k2_1d, k3_1d, indexing="ij")
        k_full_flat = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
        n_full = nx * ny * nz

        active_ops = self._build_closed_active_ops(
            (nx, ny, nz),
            eff_tr=eff_tr,
            eff_sym=eff_sym,
        )
        self._active_ops = active_ops
        self.active_tr = eff_tr
        self.active_crystal_sym = any(
            op.kind not in ("identity", "time_reversal") for op in active_ops
        )

        if len(active_ops) == 1:
            self.full_to_ibz = np.arange(n_full, dtype=np.int64)
            self.full_to_op = np.full(n_full, OP_IDENTITY, dtype=np.int16)
            self.ibz_weights = np.ones(n_full, dtype=np.int64)
            self.k_ibz_frac = k_full_flat
            self.logger.info(
                "3D k-grid %dx%dx%d: using full mesh (%d k-points, tr_symm=False, crystal_sym=False).",
                nx,
                ny,
                nz,
                n_full,
            )
            return self.k_ibz_frac

        ix, iy, iz = np.meshgrid(
            np.arange(nx, dtype=np.int64),
            np.arange(ny, dtype=np.int64),
            np.arange(nz, dtype=np.int64),
            indexing="ij",
        )

        # Evaluate the orbit of every grid point across all active symmetry operations
        # and choose the smallest flat index in each orbit as its canonical IBZ representative.
        best_rep = np.arange(n_full, dtype=np.int64)
        best_op = np.full(n_full, OP_IDENTITY, dtype=np.int16)

        for op in active_ops[1:]:
            img_idx = self._pack_op(op, ix, iy, iz, (nx, ny, nz))
            better = img_idx < best_rep
            best_rep = np.where(better, img_idx, best_rep)
            best_op = np.where(better, np.int16(op.op_id), best_op)

        unique_reps, full_to_ibz, ibz_weights = np.unique(
            best_rep,
            return_inverse=True,
            return_counts=True,
        )

        self.full_to_ibz = full_to_ibz.astype(np.int64, copy=False)
        self.full_to_op = best_op
        self.ibz_weights = ibz_weights.astype(np.int64, copy=False)
        self.k_ibz_frac = np.ascontiguousarray(k_full_flat[unique_reps], dtype=np.float64)

        op_labels = [op.label for op in active_ops if op.kind != "identity"]
        self.logger.info(
            "Symmetry reduced 3D k-grid %dx%dx%d: %d -> %d IBZ k-points "
            "(%.2fx reduction; active ops=%s, tr_symm=%s, crystal_sym=%s).",
            nx,
            ny,
            nz,
            n_full,
            self.n_ibz,
            self.reduction_factor,
            op_labels,
            self.active_tr,
            self.active_crystal_sym,
        )
        return self.k_ibz_frac

    def unpack_scalar(self, arr_ibz: np.ndarray) -> np.ndarray:
        """Unpack an invariant scalar array from ``(N_ibz, ...)`` onto ``(nx, ny, nz, ...)``."""
        arr = np.asarray(arr_ibz)
        self._require_reduced_grid(arr, name="arr_ibz")
        assert self.grid is not None and self.full_to_ibz is not None and self.full_to_op is not None

        if len(self._active_ops) <= 1:
            return arr.reshape(*self.grid, *arr.shape[1:])

        out = np.empty((self.n_full, *arr.shape[1:]), dtype=arr.dtype)
        for op in self._active_ops:
            mask = self.full_to_op == op.op_id
            if np.any(mask):
                self._unpack_scalar_op(op, arr, out, mask)
        return out.reshape(*self.grid, *arr.shape[1:])

    def unpack_eigenvectors(self, evecs_ibz: np.ndarray) -> np.ndarray:
        """Unpack eigenstates from ``(N_ibz, num_wann, num_wann)`` onto ``(nx, ny, nz, num_wann, num_wann)``."""
        evecs = np.asarray(evecs_ibz)
        self._require_reduced_grid(evecs, name="evecs_ibz")
        if evecs.ndim != 3 or evecs.shape[1] != evecs.shape[2]:
            raise SymmetryError(
                f"evecs_ibz must have shape (N_ibz, num_wann, num_wann), got {evecs.shape}."
            )
        assert self.grid is not None and self.full_to_ibz is not None and self.full_to_op is not None

        nw = evecs.shape[1]
        if len(self._active_ops) <= 1:
            return evecs.reshape(*self.grid, nw, nw)

        out = np.empty((self.n_full, nw, nw), dtype=evecs.dtype)
        for op in self._active_ops:
            mask = self.full_to_op == op.op_id
            if not np.any(mask):
                continue
            if op.kind == "identity":
                self._unpack_eigenvectors_identity(evecs, out, mask)
            elif op.kind == "time_reversal":
                self._unpack_eigenvectors_time_reversal(evecs, out, mask)
            else:
                raise SymmetryError(
                    f"Eigenvector unpacking is not supported for crystal operation {op.label!r} ({op.kind}); "
                    "crystal symmetries must be disabled when keep_eigenvectors=True."
                )
        return out.reshape(*self.grid, nw, nw)

    # ------------------------------------------------------------------
    # Private helpers & public pack/unpack for arbitrary / 2D q-point sets
    # ------------------------------------------------------------------

    @staticmethod
    def _quantize_periodic_points(
        pts_frac: np.ndarray,
        *,
        scale: int = 1_920_000,
    ) -> np.ndarray:
        """Map fractional coordinates into canonical integer keys in ``[0, scale)^3`` mod 1."""
        wrapped = np.mod(pts_frac, 1.0)
        q = np.rint(wrapped * float(scale)).astype(np.int64) % scale
        return q

    @classmethod
    def _pack_periodic_keys(
        cls,
        pts_frac: np.ndarray,
        *,
        scale: int = 1_920_000,
    ) -> np.ndarray:
        """Pack quantized periodic fractional coordinates into 1D ``int64`` keys.

        With ``scale = 1_920_000 = 2^11 * 3 * 5^4``, ``scale**3 = 7.08e18 < 2^63 - 1``
        (zero ``int64`` overflow) while keeping exact integer representation for
        common grid sizes (powers of 2 up to 2048, multiples of 3, 5, 10, 25, 100, etc.).
        """
        q = cls._quantize_periodic_points(pts_frac, scale=scale)
        return (q[:, 0] * scale + q[:, 1]) * scale + q[:, 2]

    def _build_point_ops(
        self,
        *,
        eff_inv: bool,
        eff_sym: bool,
    ) -> list[_ActiveOp]:
        """Build the closed finite point group of operations for arbitrary periodic point sets."""
        eye = np.eye(3, dtype=np.int64)
        neg_eye = -eye

        ops_by_key: dict[tuple[int, ...], _ActiveOp] = {
            tuple(eye.ravel().tolist()): _ActiveOp(
                op_id=OP_IDENTITY,
                kind="identity",
                label="E",
                recip_matrix=eye,
                includes_tr=False,
            )
        }
        ordered: list[_ActiveOp] = [ops_by_key[tuple(eye.ravel().tolist())]]

        if eff_inv:
            key = tuple(neg_eye.ravel().tolist())
            inv_op = _ActiveOp(
                op_id=OP_TIME_REVERSAL,
                kind="time_reversal",
                label="-q",
                recip_matrix=neg_eye,
                includes_tr=True,
            )
            ops_by_key[key] = inv_op
            ordered.append(inv_op)

        if eff_sym:
            for cop in self.easy_crystal_ops:
                key = tuple(cop.recip_matrix.ravel().tolist())
                if key not in ops_by_key:
                    new_op = _ActiveOp(
                        op_id=len(ordered),
                        kind=cop.kind,
                        label=cop.label,
                        recip_matrix=cop.recip_matrix,
                        includes_tr=False,
                    )
                    ops_by_key[key] = new_op
                    ordered.append(new_op)

        idx = 0
        while idx < len(ordered):
            op_a = ordered[idx]
            for op_b in list(ordered):
                prod = op_a.recip_matrix @ op_b.recip_matrix
                key = tuple(prod.ravel().tolist())
                if key not in ops_by_key:
                    comp = _ActiveOp(
                        op_id=len(ordered),
                        kind="composite",
                        label=f"{op_a.label}*{op_b.label}",
                        recip_matrix=prod,
                        includes_tr=(op_a.includes_tr ^ op_b.includes_tr),
                    )
                    ops_by_key[key] = comp
                    ordered.append(comp)
            idx += 1

        return ordered

    def reduce_points(
        self,
        q_frac: np.ndarray,
        *,
        active_mask: np.ndarray | None = None,
        always_even_inversion: bool = False,
        apply_tr: bool | None = None,
        apply_sym: bool | None = None,
        grid: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        """Reduce an arbitrary array of fractional wavevectors (e.g., 2D ``q``-plane or shell points) to irreducible points.

        Fully vectorized in NumPy using closed-group orbit minimization
        (``np.searchsorted`` on sorted packed ``int64`` keys). Works seamlessly for
        both fractional boxes (``[0, 1]^2``, ``[-0.5, 0.5]^2``), Cartesian ``--bz``
        planes, and sparse subsets of regular periodic 3D meshes (pass ``grid``
        for exact integer-arithmetic grid keys with zero quantization rounding).

        Args:
            q_frac: Fractional coordinates of shape ``(*spatial_shape, 3)``.
            active_mask: Optional boolean mask of shape ``(*spatial_shape,)``; points
                with ``False`` are skipped and filled with ``NaN`` upon unpacking.
            always_even_inversion: If ``True`` (for bare static :math:`\\xi(\\mathbf{q})`
                and :math:`\\chi_0(\\mathbf{q})` which satisfy ``f(-q) == f(q)`` even
                without Hamiltonian TRS), applies :math:`\\mathbf{q} \\leftrightarrow -\\mathbf{q}`
                whenever ``tr_symm`` was not explicitly disabled (``tr_symm=False``).
            apply_tr: Optional explicit override for inversion / time-reversal reduction.
            apply_sym: Optional explicit override for crystal symmetry reduction.
            grid: Optional periodic integer mesh shape ``(nx, ny, nz)`` when ``q_frac``
                points are known to lie on that uniform mesh (enables exact integer
                arithmetic and skips sorting when keys are already strictly increasing).

        Returns:
            Array ``q_ibz_frac`` of shape ``(N_ibz, 3)`` of unique irreducible wavevectors.
        """
        q_arr = np.asarray(q_frac, dtype=np.float64)
        if q_arr.ndim < 2 or q_arr.shape[-1] != 3:
            raise SymmetryError(
                f"q_frac must have trailing shape (..., 3), got {q_arr.shape}."
            )

        spatial_shape = q_arr.shape[:-1]
        n_total = int(np.prod(spatial_shape))
        q_flat = q_arr.reshape(n_total, 3)

        if active_mask is not None:
            mask_arr = np.asarray(active_mask, dtype=bool)
            if mask_arr.shape != spatial_shape:
                raise SymmetryError(
                    f"active_mask shape {mask_arr.shape} does not match q_frac spatial shape {spatial_shape}."
                )
            active_idx = np.flatnonzero(mask_arr.ravel())
        else:
            active_idx = np.arange(n_total, dtype=np.int64)

        self._pt_shape = spatial_shape
        self._pt_active_idx = active_idx

        n_act = int(active_idx.size)
        if n_act == 0:
            self._pt_active_to_ibz = np.empty((0,), dtype=np.int64)
            self._pt_n_ibz = 0
            return np.empty((0, 3), dtype=np.float64)

        if apply_tr is not None:
            eff_inv = bool(apply_tr)
        elif always_even_inversion:
            eff_inv = self.tr_symm_requested is not False
        else:
            eff_inv = self.use_tr

        if apply_sym is not None:
            eff_sym = bool(apply_sym) and bool(self.easy_crystal_ops)
        else:
            eff_sym = self.use_sym and bool(self.easy_crystal_ops)

        q_act = q_flat[active_idx]
        ops = self._build_point_ops(eff_inv=eff_inv, eff_sym=eff_sym)

        # Choose exact integer grid keys when `grid` is provided and all points lie on it;
        # otherwise use packed int64 quantized periodic keys.
        use_int_grid = False
        ijk_act: np.ndarray | None = None
        n_vec: np.ndarray | None = None
        if grid is not None:
            fnx, fny, fnz = int(grid[0]), int(grid[1]), int(grid[2])
            if fnx >= 1 and fny >= 1 and fnz >= 1:
                n_vec = np.array([fnx, fny, fnz], dtype=np.int64)
                scaled = q_act * n_vec.astype(np.float64)
                rounded = np.rint(scaled)
                if np.all(np.abs(scaled - rounded) < 1e-6):
                    ijk_act = rounded.astype(np.int64) % n_vec
                    keys = (ijk_act[:, 0] * fny + ijk_act[:, 1]) * fnz + ijk_act[:, 2]
                    use_int_grid = True

        if not use_int_grid:
            keys = self._pack_periodic_keys(q_act)

        # Fast path when keys are already strictly sorted & unique (e.g. Fermi3DShell active_point_indices).
        if n_act <= 1 or bool(np.all(keys[1:] > keys[:-1])):
            uniq_keys = keys
            q_uniq = q_act
            ijk_uniq = ijk_act
            act_to_uniq: np.ndarray | None = None
        else:
            uniq_keys, first_idx, act_to_uniq = np.unique(
                keys, return_index=True, return_inverse=True
            )
            q_uniq = q_act[first_idx]
            ijk_uniq = ijk_act[first_idx] if ijk_act is not None else None

        u_count = int(uniq_keys.size)
        # Because `ops` is a closed finite group, the equivalence class of every u in S is
        # {g(u) mod 1 : g in ops} intersect S; its minimum index in 0..u_count-1 is canonical
        # without requiring union-find.
        idx_arange = np.arange(u_count, dtype=np.int64)
        canon = idx_arange.copy()
        used_labels: list[str] = []

        for op in ops[1:]:
            if use_int_grid:
                assert ijk_uniq is not None and n_vec is not None and grid is not None
                fnx, fny, fnz = int(grid[0]), int(grid[1]), int(grid[2])
                if self._is_grid_compatible(op.recip_matrix, (fnx, fny, fnz)):
                    img_ijk = (ijk_uniq @ op.recip_matrix.T) % n_vec
                    img_keys = (img_ijk[:, 0] * fny + img_ijk[:, 1]) * fnz + img_ijk[:, 2]
                    pos = np.searchsorted(uniq_keys, img_keys)
                    in_bounds = pos < u_count
                    safe_pos = np.where(in_bounds, pos, 0)
                    matched = in_bounds & (uniq_keys[safe_pos] == img_keys)
                    if np.any(matched):
                        if np.any(safe_pos[matched] != idx_arange[matched]):
                            used_labels.append(op.label)
                        np.minimum(canon, np.where(matched, safe_pos, u_count), out=canon)
                else:
                    # Anisotropic grid: only points whose transformed coordinates land on the grid can match.
                    img_scaled = (q_uniq @ op.recip_matrix.T) * n_vec.astype(np.float64)
                    img_round = np.rint(img_scaled)
                    on_grid = np.all(np.abs(img_scaled - img_round) < 1e-6, axis=1)
                    if np.any(on_grid):
                        src_idx = np.flatnonzero(on_grid)
                        img_ijk_sub = img_round[src_idx].astype(np.int64) % n_vec
                        img_keys_sub = (
                            (img_ijk_sub[:, 0] * fny + img_ijk_sub[:, 1]) * fnz
                            + img_ijk_sub[:, 2]
                        )
                        pos = np.searchsorted(uniq_keys, img_keys_sub)
                        in_bounds = pos < u_count
                        safe_pos = np.where(in_bounds, pos, 0)
                        matched = in_bounds & (uniq_keys[safe_pos] == img_keys_sub)
                        if np.any(matched):
                            m_src = src_idx[matched]
                            m_dst = safe_pos[matched]
                            if np.any(m_dst != m_src):
                                used_labels.append(op.label)
                            np.minimum(canon[m_src], m_dst, out=canon[m_src])
            else:
                img_keys = self._pack_periodic_keys(q_uniq @ op.recip_matrix.T)
                pos = np.searchsorted(uniq_keys, img_keys)
                in_bounds = pos < u_count
                safe_pos = np.where(in_bounds, pos, 0)
                matched = in_bounds & (uniq_keys[safe_pos] == img_keys)
                if np.any(matched):
                    if np.any(safe_pos[matched] != idx_arange[matched]):
                        used_labels.append(op.label)
                    np.minimum(canon, np.where(matched, safe_pos, u_count), out=canon)

        unique_reps, uniq_to_ibz = np.unique(canon, return_inverse=True)
        active_to_ibz = uniq_to_ibz if act_to_uniq is None else uniq_to_ibz[act_to_uniq]

        self._pt_active_to_ibz = active_to_ibz.astype(np.int64, copy=False)
        self._pt_n_ibz = int(unique_reps.size)
        q_ibz = np.ascontiguousarray(q_uniq[unique_reps], dtype=np.float64)

        self.logger.info(
            "Symmetry reduced q-point set: %d total (%d active) -> %d irreducible q-points "
            "(%.2fx active reduction; matched ops=%s).",
            n_total,
            n_act,
            self._pt_n_ibz,
            float(n_act) / float(self._pt_n_ibz) if self._pt_n_ibz > 0 else 1.0,
            used_labels,
        )
        return q_ibz

    def unpack_points(
        self,
        arr_ibz: np.ndarray,
        *,
        fill_value: float = float("nan"),
    ) -> np.ndarray:
        """Unpack scalar values evaluated on ``q_ibz_frac`` back onto the original ``reduce_points`` shape."""
        if (
            self._pt_shape is None
            or self._pt_active_idx is None
            or self._pt_active_to_ibz is None
        ):
            raise SymmetryError("Symmetry.reduce_points() must be called before unpack_points().")

        arr = np.asarray(arr_ibz)
        if arr.ndim < 1 or arr.shape[0] != self._pt_n_ibz:
            raise SymmetryError(
                f"arr_ibz leading dimension {arr.shape[0] if arr.ndim >= 1 else None} "
                f"does not match n_ibz={self._pt_n_ibz}."
            )

        n_total = int(np.prod(self._pt_shape))
        out_dtype = np.result_type(arr.dtype, np.float64) if np.isnan(fill_value) else arr.dtype
        out = np.full((n_total, *arr.shape[1:]), fill_value, dtype=out_dtype)
        if self._pt_n_ibz > 0:
            out[self._pt_active_idx] = arr[self._pt_active_to_ibz]
        return out.reshape(*self._pt_shape, *arr.shape[1:])
