"""Reciprocal-space symmetry reduction and unpacking for ``qm-wannier``.

Currently implements **time-reversal symmetry (TRS)** (:math:`\\mathbf{k} \\leftrightarrow -\\mathbf{k}`),
with an internal operation-indexed map (``full_to_ibz``, ``full_to_op``,
``ibz_weights``) structured so crystallographic point-group symmetries can be
added cleanly in the future.

Design notes:
    - Intentionally decoupled from :mod:`qm_wannier.fermi3d` (no circular
      imports) so the same :class:`Symmetry` reducer can later be reused for
      2D Fermi surfaces, DOS, nesting, and Lindhard susceptibility
      :math:`\\chi(\\mathbf{q})`.
    - TRS is auto-detected directly from the tight-binding Hamiltonian
      :class:`~qm_wannier.io.HRData` in a few milliseconds by comparing
      :math:`E_n(\\mathbf{k})` vs :math:`E_n(-\\mathbf{k})` at generic
      :math:`\\mathbf{k}`-points, falling back to full-grid evaluation if TRS
      is absent or cannot be verified.
    - Also verifies basis-level :math:`\\mathcal{T}`-covariance
      (:math:`\\text{Im}\\,H(\\mathbf{R}) = 0` for non-SOC;
      :math:`U H(\\mathbf{R})^* U^\\dagger = H(\\mathbf{R})` for spinors) so
      eigenvector / Wannier-weight unpacking never silently corrupts SOC
      projections when MLWF optimization breaks canonical spinor pairing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qm_wannier.io import HRData, configure_logging

DEFAULT_TR_EIG_TOL: float = 1e-3
"""Default eigenvalue tolerance (in **eV**) for detecting :math:`E_n(\\mathbf{k}) = E_n(-\\mathbf{k})`."""

DEFAULT_TR_BASIS_TOL: float = 1e-3
"""Default Hamiltonian matrix tolerance (in **eV**) for Wannier-basis TRS covariance."""

# Operation indices stored in Symmetry.full_to_op (extensible to space-group ops).
OP_IDENTITY: int = 0
OP_TIME_REVERSAL: int = 1


class SymmetryError(Exception):
    """Raised on invalid symmetry reduction or unpacking requests."""


@dataclass(frozen=True)
class TRDetectionResult:
    """Diagnostic summary of time-reversal symmetry checks on an :class:`HRData` Hamiltonian.

    Attributes:
        has_tr_eigenvalues: ``True`` if :math:`\\max_n |E_n(\\mathbf{k}) - E_n(-\\mathbf{k})| \\le \\text{tol}`
            across random generic :math:`\\mathbf{k}`-points.
        max_eigenvalue_diff: Maximum observed :math:`|E_n(\\mathbf{k}) - E_n(-\\mathbf{k})|` in **eV**.
        has_tr_basis: ``True`` if the real-space Wannier basis itself obeys canonical
            :math:`\\mathcal{T}`-covariance (:math:`\\text{Im}\\,H(\\mathbf{R}) = 0` for non-SOC, or
            :math:`U H(\\mathbf{R})^* U^\\dagger = H(\\mathbf{R})` for spinors).
        max_basis_diff: Maximum basis-level TRS deviation in **eV**.
        basis_operator: Unitary spin-flip matrix :math:`U = I_{\\text{orb}} \\otimes i\\sigma_y`
            (shape ``(num_wann, num_wann)``) for spinor Hamiltonians when ``has_tr_basis=True``,
            or ``None`` for non-SOC (pure complex conjugation) / non-covariant bases.
    """

    has_tr_eigenvalues: bool
    max_eigenvalue_diff: float
    has_tr_basis: bool
    max_basis_diff: float
    basis_operator: np.ndarray | None = None


def _apply_spinor_tr_to_hoppings(
    hoppings: np.ndarray,
    spin_order: str | None,
) -> np.ndarray:
    """Compute :math:`U H(\\mathbf{R})^* U^\\dagger` in :math:`O(N_R N_w^2)` via spin-block slicing.

    For :math:`U = I_{\\text{orb}} \\otimes i\\sigma_y`, each 2x2 spin block transforms as::

        [[H_uu, H_ud], [H_du, H_dd]]  ->  [[H_dd*, -H_du*], [-H_ud*, H_uu*]]
    """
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
    """Lightweight eigenvalue evaluation at a small set of test k-points (avoids importing bands.py)."""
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
    """Detect whether ``hr`` satisfies time-reversal symmetry (eigenvalue & basis levels).

    Evaluates :math:`E_n(\\mathbf{k})` vs :math:`E_n(-\\mathbf{k})` at ``n_test``
    generic low-symmetry :math:`\\mathbf{k}`-points (typically < 2 ms), and also
    tests whether the Wannier basis itself obeys canonical :math:`\\mathcal{T}`-covariance.
    """
    if hr.nrpts == 0 or hr.num_wann == 0:
        return TRDetectionResult(
            has_tr_eigenvalues=False,
            max_eigenvalue_diff=float("inf"),
            has_tr_basis=False,
            max_basis_diff=float("inf"),
            basis_operator=None,
        )

    rng = np.random.default_rng(seed)
    # Choose generic non-TRIM fractional points well away from 0 and 0.5.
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
        basis_op = None
    else:
        max_basis_diff = float(np.max(np.abs(hr.hoppings.imag)))
        has_tr_basis = bool(np.isfinite(max_basis_diff) and max_basis_diff <= basis_tol)
        basis_op = None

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
        basis_operator=basis_op,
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


class Symmetry:
    """Reciprocal-space k-grid symmetry reducer and regular-mesh unpacker.

    Generates the reduced (IBZ) k-point list from a regular ``(nx, ny, nz)``
    periodic grid on ``[0, 1)^3``, stores the compact mapping from every full-grid
    point back to its IBZ representative and symmetry operation, and unpacks
    computed scalars (energies, velocities, weights) or eigenvectors back onto
    the regular ``(nx, ny, nz, ...)`` mesh.

    Example::

        sym = Symmetry(hr, tr_symm=None)          # auto-detect TRS
        k_ibz = sym.reduce_grid((31, 31, 31))     # ~50% fewer k-points
        e_ibz = diagonalize(k_ibz)
        energies_3d = sym.unpack_scalar(e_ibz)    # shape (31, 31, 31, num_wann)
    """

    def __init__(
        self,
        hr: HRData | None = None,
        *,
        tr_symm: bool | None = None,
        tol: float = DEFAULT_TR_EIG_TOL,
        basis_tol: float = DEFAULT_TR_BASIS_TOL,
        verbosity: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.hr = hr
        self.tr_symm_requested: bool | None = tr_symm
        self.tol = float(tol)
        self.basis_tol = float(basis_tol)
        self.logger = configure_logging(verbosity, logger=logger)
        self.tr_info: TRDetectionResult | None = None

        # Resolve effective time-reversal symmetry setting:
        #   tr_symm=None  -> auto-detect from `hr`, fallback to False if unable/absent.
        #   tr_symm=False -> explicitly disabled.
        #   tr_symm=True  -> explicitly enabled (still checks `hr` and warns if broken).
        if tr_symm is False:
            self.use_tr: bool = False
            self.logger.info("Time-reversal symmetry explicitly disabled (--no-tr-symm).")
        elif hr is None:
            if tr_symm is True:
                self.use_tr = True
                self.logger.info(
                    "Time-reversal symmetry enabled explicitly without HRData verification."
                )
            else:
                self.use_tr = False
                self.logger.info(
                    "No HRData provided for time-reversal auto-detection; "
                    "falling back to full k-grid (no TRS)."
                )
        else:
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
                    "falling back to full k-grid (--no-tr-symm).",
                    exc,
                )
                self.tr_info = None

            if tr_symm is True:
                self.use_tr = True
                if self.tr_info is not None and not self.tr_info.has_tr_eigenvalues:
                    self.logger.warning(
                        "Time-reversal symmetry was forced (--tr-symm), but the Hamiltonian "
                        "shows max|E(k) - E(-k)| = %.3e eV (exceeds tolerance %.1e eV). "
                        "Results may be inaccurate for a magnetic / TRS-breaking system.",
                        self.tr_info.max_eigenvalue_diff,
                        self.tol,
                    )
            else:
                self.use_tr = bool(
                    self.tr_info is not None and self.tr_info.has_tr_eigenvalues
                )
                if not self.use_tr and self.tr_info is not None:
                    self.logger.info(
                        "Time-reversal symmetry not detected (max|E(k)-E(-k)|=%.3e eV > %.1e eV); "
                        "using full 3D k-grid.",
                        self.tr_info.max_eigenvalue_diff,
                        self.tol,
                    )

        # Populated by reduce_grid()
        self.grid: tuple[int, int, int] | None = None
        self.active_tr: bool = False
        self.k1_1d: np.ndarray | None = None
        self.k2_1d: np.ndarray | None = None
        self.k3_1d: np.ndarray | None = None
        self.k_ibz_frac: np.ndarray | None = None
        self.full_to_ibz: np.ndarray | None = None
        self.full_to_op: np.ndarray | None = None
        self.ibz_weights: np.ndarray | None = None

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

    def can_reduce_for(
        self,
        *,
        need_weights: bool = False,
        keep_eigenvectors: bool = False,
        spinors: bool = False,
        wf_indices_0based: Sequence[int] | None = None,
    ) -> tuple[bool, str | None]:
        """Check whether TRS reduction is physically valid for the requested observables.

        Eigenvalues :math:`E_n(\\mathbf{k})` and velocity magnitudes
        :math:`|\\nabla_{\\mathbf{k}} E_n(\\mathbf{k})|` are always even under
        time-reversal when ``self.use_tr`` is active. Wannier weights and
        eigenvectors additionally require a :math:`\\mathcal{T}`-covariant
        Wannier basis (and spin-paired orbital subsets for spinor weights).

        Returns:
            ``(can_reduce, warning_reason)`` where ``warning_reason`` is ``None``
            when no fallback warning is needed.
        """
        if not self.use_tr:
            return False, None

        if not need_weights and not keep_eigenvectors:
            return True, None

        # Basis-level TRS covariance check for eigenvectors or orbital weights.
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

    def reduce_grid(
        self,
        grid: tuple[int, int, int],
        *,
        apply_tr: bool | None = None,
    ) -> np.ndarray:
        """Generate the periodic 3D grid and reduce it to irreducible k-points.

        Args:
            grid: 3D mesh dimensions ``(nx, ny, nz)`` on ``[0, 1)^3``.
            apply_tr: Optional override for whether to apply TRS reduction
                (defaults to ``self.use_tr``).

        Returns:
            Array ``k_ibz_frac`` of shape ``(N_ibz, 3)`` containing fractional
            coordinates of the unique irreducible k-points.
        """
        if len(grid) != 3:
            raise SymmetryError(f"grid must be a 3-tuple (nx, ny, nz), got {grid!r}.")
        nx, ny, nz = (int(grid[0]), int(grid[1]), int(grid[2]))
        if nx < 1 or ny < 1 or nz < 1:
            raise SymmetryError(f"grid dimensions must be positive, got {(nx, ny, nz)}.")

        eff_tr = self.use_tr if apply_tr is None else bool(apply_tr)
        self.grid = (nx, ny, nz)
        self.active_tr = eff_tr

        k1_1d = np.linspace(0.0, 1.0, nx, endpoint=False, dtype=np.float64)
        k2_1d = np.linspace(0.0, 1.0, ny, endpoint=False, dtype=np.float64)
        k3_1d = np.linspace(0.0, 1.0, nz, endpoint=False, dtype=np.float64)
        self.k1_1d = k1_1d
        self.k2_1d = k2_1d
        self.k3_1d = k3_1d

        g1, g2, g3 = np.meshgrid(k1_1d, k2_1d, k3_1d, indexing="ij")
        k_full_flat = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
        n_full = nx * ny * nz

        if not eff_tr:
            self.full_to_ibz = np.arange(n_full, dtype=np.int64)
            self.full_to_op = np.full(n_full, OP_IDENTITY, dtype=np.int8)
            self.ibz_weights = np.ones(n_full, dtype=np.int64)
            self.k_ibz_frac = k_full_flat
            self.logger.info(
                "3D k-grid %dx%dx%d: using full mesh (%d k-points, tr_symm=False).",
                nx,
                ny,
                nz,
                n_full,
            )
            return self.k_ibz_frac

        # Vectorized mapping: (ix, iy, iz) <-> (-ix % nx, -iy % ny, -iz % nz).
        ix, iy, iz = np.meshgrid(
            np.arange(nx, dtype=np.int64),
            np.arange(ny, dtype=np.int64),
            np.arange(nz, dtype=np.int64),
            indexing="ij",
        )
        flat_idx = ((ix * ny + iy) * nz + iz).ravel()
        partner_idx = ((((-ix) % nx) * ny + ((-iy) % ny)) * nz + ((-iz) % nz)).ravel()

        canonical_rep = np.minimum(flat_idx, partner_idx)
        is_tr_mapped = flat_idx > partner_idx

        unique_reps, full_to_ibz, ibz_weights = np.unique(
            canonical_rep,
            return_inverse=True,
            return_counts=True,
        )

        self.full_to_ibz = full_to_ibz.astype(np.int64, copy=False)
        self.full_to_op = np.where(
            is_tr_mapped, OP_TIME_REVERSAL, OP_IDENTITY
        ).astype(np.int8)
        self.ibz_weights = ibz_weights.astype(np.int64, copy=False)
        self.k_ibz_frac = np.ascontiguousarray(k_full_flat[unique_reps], dtype=np.float64)

        self.logger.info(
            "Symmetry reduced 3D k-grid %dx%dx%d: %d -> %d IBZ k-points "
            "(%.2fx reduction, tr_symm=True).",
            nx,
            ny,
            nz,
            n_full,
            self.n_ibz,
            self.reduction_factor,
        )
        return self.k_ibz_frac

    def _require_reduced_grid(self, arr: np.ndarray, *, name: str) -> None:
        if self.grid is None or self.full_to_ibz is None or self.full_to_op is None:
            raise SymmetryError("Symmetry.reduce_grid() must be called before unpacking.")
        if arr.ndim < 1 or arr.shape[0] != self.n_ibz:
            raise SymmetryError(
                f"{name} leading dimension {arr.shape[0] if arr.ndim >= 1 else None} "
                f"does not match n_ibz={self.n_ibz}."
            )

    def unpack_scalar(self, arr_ibz: np.ndarray) -> np.ndarray:
        """Unpack an even scalar array from ``(N_ibz, ...)`` onto the regular ``(nx, ny, nz, ...)`` mesh.

        Suitable for band energies :math:`E_n(\\mathbf{k})`, speed magnitudes
        :math:`|\\nabla_{\\mathbf{k}} E_n(\\mathbf{k})|`, and TRS-even Wannier
        weights.
        """
        arr = np.asarray(arr_ibz)
        self._require_reduced_grid(arr, name="arr_ibz")
        assert self.grid is not None and self.full_to_ibz is not None

        if not self.active_tr:
            return arr.reshape(*self.grid, *arr.shape[1:])
        return arr[self.full_to_ibz].reshape(*self.grid, *arr.shape[1:])

    def unpack_eigenvectors(self, evecs_ibz: np.ndarray) -> np.ndarray:
        """Unpack eigenstates from ``(N_ibz, num_wann, num_wann)`` onto ``(nx, ny, nz, num_wann, num_wann)``.

        Applies the antiunitary time-reversal action to TRS-mapped k-points:
        complex conjugation :math:`c^*` for non-SOC real Hamiltonians, or
        :math:`U c^*` (:math:`U = I_{\\text{orb}} \\otimes i\\sigma_y`) for
        verified :math:`\\mathcal{T}`-covariant spinor Hamiltonians.
        """
        evecs = np.asarray(evecs_ibz)
        self._require_reduced_grid(evecs, name="evecs_ibz")
        if evecs.ndim != 3 or evecs.shape[1] != evecs.shape[2]:
            raise SymmetryError(
                f"evecs_ibz must have shape (N_ibz, num_wann, num_wann), got {evecs.shape}."
            )
        assert self.grid is not None and self.full_to_ibz is not None and self.full_to_op is not None

        nw = evecs.shape[1]
        if not self.active_tr:
            return evecs.reshape(*self.grid, nw, nw)

        full = evecs[self.full_to_ibz].copy()
        tr_mask = self.full_to_op == OP_TIME_REVERSAL
        if np.any(tr_mask):
            if self.hr is not None and self.hr.spinors:
                full[tr_mask] = _apply_spinor_tr_to_eigenvectors(
                    full[tr_mask], self.hr.spin_order
                )
            else:
                full[tr_mask] = full[tr_mask].conj()

        return full.reshape(*self.grid, nw, nw)
