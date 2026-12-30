"""Bare Fermi-surface nesting function and bare Lindhard polarizability for ``qm-wannier``.

Provides 1D response calculations along high-symmetry reciprocal-space paths
(:math:`\\mathbf{q}`-paths), reusing :class:`~qm_wannier.fermi3d.Fermi3DWorkflow`
(or precomputed ``.bxsf`` grids loaded via :func:`~qm_wannier.fermi3d.read_bxsf`)
for the electronic dispersion and :class:`~qm_wannier.bands.BandStructurePlotter`
(as a single-band curve) for high-symmetry path plotting.

Physical definitions and units:
    - **Bare Fermi-surface nesting function** :math:`\\xi(\\mathbf{q})` (**eV^-2** per unit cell):

      .. math::

          \\xi(\\mathbf{q}) = \\frac{1}{N_k} \\sum_{\\mathbf{k}, n, m}
              \\delta_\\sigma(\\varepsilon_{n,\\mathbf{k}} - E_F)\\,
              \\delta_\\sigma(\\varepsilon_{m,\\mathbf{k}+\\mathbf{q}} - E_F)

      with Gaussian broadening
      :math:`\\delta_\\sigma(x) = (\\sqrt{2\\pi}\\,\\sigma)^{-1} \\exp(-x^2 / (2\\sigma^2))`.

    - **Bare static Lindhard polarizability** :math:`\\chi_0(\\mathbf{q})` (**eV^-1** per unit cell,
      positive sign convention so peaks signal CDW/SDW instabilities):

      .. math::

          \\chi_0(\\mathbf{q}) = -\\frac{1}{N_k} \\sum_{\\mathbf{k}, n, m}
              \\operatorname{Re}\\!\\left[
                  \\frac{f(\\varepsilon_{n,\\mathbf{k}}) - f(\\varepsilon_{m,\\mathbf{k}+\\mathbf{q}})}
                       {\\varepsilon_{n,\\mathbf{k}} - \\varepsilon_{m,\\mathbf{k}+\\mathbf{q}} + i\\eta}
              \\right]

      using the Fermi-Dirac distribution :math:`f(\\varepsilon) = [\\exp((\\varepsilon - E_F)/(k_B T)) + 1]^{-1}`.
      In the :math:`\\varepsilon_{n,\\mathbf{k}} \\to \\varepsilon_{m,\\mathbf{k}+\\mathbf{q}}`
      limit (including intraband :math:`\\mathbf{q} \\to \\mathbf{0}`), the exact analytical
      derivative :math:`-\\partial f / \\partial \\varepsilon = f(1 - f) / (k_B T)` is used
      so :math:`\\chi_0(\\mathbf{0})` approaches the Fermi-level DOS smoothly without a
      spurious zero dip.

    - Sums are bare band sums (no extra spin-degeneracy factor of 2).
    - Arbitrary continuous :math:`\\mathbf{q}`-vectors along a path are evaluated on
      the periodic 3D grid via vectorized trilinear periodic shifting (exact integer
      ``np.roll`` whenever :math:`\\mathbf{q}` is commensurate with the mesh).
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
    DEFAULT_COLORMAP,
    DEFAULT_NUM_TICKS,
    BandPlotConfig,
    BandsError,
    BandStructurePlotter,
    BandStructureResult,
    ResolvedKPath,
    build_kpath_mesh,
    parse_kpath_spec,
    resolve_kpath_with_seekpath,
)
from qm_wannier.fermi2d import (
    _AXIS_INDEX,
    _FREE_AXES,
    Fermi2DError,
    FixedAxis,
    compute_bz_slice_polygon,
)
from qm_wannier.fermi3d import (
    DEFAULT_FERMI3D_GRID,
    Fermi3DConfig,
    Fermi3DError,
    Fermi3DResult,
    Fermi3DWorkflow,
    read_bxsf,
    validate_bxsf_consistency,
)
from qm_wannier.io import HRData, SpinMetadata, WoutData, configure_logging, read_hr_dat
from qm_wannier.symmetry import Symmetry, SymmetryError

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

ResponseMode = Literal["nesting", "lindhard"]

KB_EV_PER_K: float = 8.617333262e-5
"""Boltzmann constant :math:`k_B` in **eV / K** (CODATA 2018)."""

DEFAULT_NESTING_SMEARING: float = 0.05
"""Default Gaussian broadening :math:`\\sigma` in **eV** for bare nesting :math:`\\xi(\\mathbf{q})`."""

DEFAULT_LINDHARD_SMEARING: float = 0.025
"""Default Fermi-Dirac thermal smearing :math:`k_B T` in **eV** (~290 K) for :math:`\\chi_0(\\mathbf{q})`."""

DEFAULT_LINDHARD_ETA: float = 0.0
"""Default imaginary frequency damping :math:`\\eta` in **eV** for static :math:`\\chi_0(\\mathbf{q})`."""

DEFAULT_RESPONSE2D_QGRID: tuple[int, int] = (51, 51)
"""Default 2D :math:`\\mathbf{q}`-plane mesh resolution ``(nqx, nqy)`` for ``nesting2D`` / ``lindhard2D``."""

_UNSET: Any = object()


class ResponseError(Exception):
    """Raised on invalid nesting or Lindhard response configuration or calculation inputs."""


# ---------------------------------------------------------------------------
# Fast periodic 3D trilinear shifting helper
# ---------------------------------------------------------------------------


def _shift_periodic_3d(arr: np.ndarray, q_frac: np.ndarray) -> np.ndarray:
    """Evaluate ``arr(k + q)`` on a periodic ``(nx, ny, nz, ...)`` grid via trilinear interpolation.

    Because every grid point shifts by the same ``q_frac``, this reduces to a
    weighted sum of at most 8 ``np.roll`` views (and a single exact ``np.roll``
    when ``q_frac`` is commensurate with ``(nx, ny, nz)``).
    """
    nx, ny, nz = arr.shape[:3]
    ux = (float(q_frac[0]) * nx) % nx
    uy = (float(q_frac[1]) * ny) % ny
    uz = (float(q_frac[2]) * nz) % nz

    sx = int(np.floor(ux)) % nx
    sy = int(np.floor(uy)) % ny
    sz = int(np.floor(uz)) % nz

    tx = ux - np.floor(ux)
    ty = uy - np.floor(uy)
    tz = uz - np.floor(uz)

    # Fast exact path when q falls on the discrete mesh.
    if tx < 1e-12 and ty < 1e-12 and tz < 1e-12:
        return np.roll(arr, shift=(-sx, -sy, -sz), axis=(0, 1, 2))

    # Build 1D weights only along non-zero fractional axes (2, 4, or 8 rolls).
    x_terms = [(sx, 1.0 - tx), ((sx + 1) % nx, tx)] if tx >= 1e-12 else [(sx, 1.0)]
    y_terms = [(sy, 1.0 - ty), ((sy + 1) % ny, ty)] if ty >= 1e-12 else [(sy, 1.0)]
    z_terms = [(sz, 1.0 - tz), ((sz + 1) % nz, tz)] if tz >= 1e-12 else [(sz, 1.0)]

    out = np.zeros_like(arr)
    for rx, wx in x_terms:
        for ry, wy in y_terms:
            wxy = wx * wy
            for rz, wz in z_terms:
                w = wxy * wz
                if w > 0.0:
                    out += w * np.roll(arr, shift=(-rx, -ry, -rz), axis=(0, 1, 2))
    return out


# ---------------------------------------------------------------------------
# Bare Nesting Function and Bare Lindhard Polarizability Kernels
# ---------------------------------------------------------------------------


def _gaussian_delta(x: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized Gaussian approximation to :math:`\\delta(x)` in **eV^-1**."""
    inv_sqrt_2pi_s = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    u = x / sigma
    return inv_sqrt_2pi_s * np.exp(-0.5 * u * u)


def _fermi_dirac(e_rel: np.ndarray, kbt: float) -> np.ndarray:
    """Numerically overflow-safe Fermi-Dirac occupation :math:`f(E - E_F)`."""
    x = np.clip(e_rel / kbt, -500.0, 500.0)
    return 1.0 / (np.exp(x) + 1.0)


def compute_nesting_1d(
    fermi3d: Fermi3DResult,
    q_frac: np.ndarray,
    *,
    fermi_energy: float | None = None,
    smearing: float = DEFAULT_NESTING_SMEARING,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Compute the bare Fermi-surface nesting function :math:`\\xi(\\mathbf{q})` (**eV^-2**).

    Uses the exact factorization
    :math:`\\xi(\\mathbf{q}) = \\frac{1}{N_k} \\sum_{\\mathbf{k}} D(\\mathbf{k}) D(\\mathbf{k}+\\mathbf{q})`
    where :math:`D(\\mathbf{k}) = \\sum_n \\delta_\\sigma(\\varepsilon_{n,\\mathbf{k}} - E_F)`,
    evaluating :math:`\\delta_\\sigma` on the trilinearly shifted band energies
    :math:`\\varepsilon_{m,\\mathbf{k}+\\mathbf{q}}` over all Fermi-active bands.
    """
    if smearing <= 0.0:
        raise ResponseError(f"Nesting Gaussian smearing must be > 0 eV, got {smearing}.")
    q_arr = np.asarray(q_frac, dtype=np.float64)
    if q_arr.ndim != 2 or q_arr.shape[1] != 3:
        raise ResponseError(f"q_frac must have shape (N_q, 3), got {q_arr.shape}.")

    t0 = time.perf_counter()
    ef = fermi3d.fermi_energy if fermi_energy is None else float(fermi_energy)
    e_rel = fermi3d.shifted_energies(ef)  # (nx, ny, nz, nbands)
    nx, ny, nz, nbands = e_rel.shape
    n_k = nx * ny * nz

    # Restrict strictly to bands that come within 8*sigma of E_F (exp(-32) ~ 1e-14).
    cutoff = 8.0 * smearing
    b_min = np.min(e_rel, axis=(0, 1, 2))
    b_max = np.max(e_rel, axis=(0, 1, 2))
    active_bands = [b for b in range(nbands) if b_max[b] >= -cutoff and b_min[b] <= cutoff]

    n_q = q_arr.shape[0]
    if not active_bands:
        if logger is not None:
            logger.warning(
                "No bands lie within +/- %.3f eV of E_F=%.4f eV; nesting xi(q) is identically 0.",
                cutoff,
                ef,
            )
        return np.zeros(n_q, dtype=np.float64)

    e_act = np.ascontiguousarray(e_rel[:, :, :, active_bands], dtype=np.float64)
    # D(k) = sum_n delta_sigma(E_{n,k} - E_F), shape (nx, ny, nz)
    d_k = np.sum(_gaussian_delta(e_act, smearing), axis=-1)
    d_k_flat = d_k.ravel()

    xi = np.empty(n_q, dtype=np.float64)
    inv_nk = 1.0 / float(n_k)
    for iq in range(n_q):
        e_shift = _shift_periodic_3d(e_act, q_arr[iq])
        d_kq = np.sum(_gaussian_delta(e_shift, smearing), axis=-1).ravel()
        xi[iq] = float(np.dot(d_k_flat, d_kq)) * inv_nk

    if logger is not None:
        logger.info(
            "Computed nesting1D: %d q-points on %dx%dx%d mesh (%d/%d active bands, "
            "E_F=%.4f eV, sigma=%.4f eV) in %.3f s [min=%.4e, max=%.4e eV^-2].",
            n_q,
            nx,
            ny,
            nz,
            len(active_bands),
            nbands,
            ef,
            smearing,
            time.perf_counter() - t0,
            float(np.min(xi)) if n_q else 0.0,
            float(np.max(xi)) if n_q else 0.0,
        )
    return xi


def compute_lindhard_1d(
    fermi3d: Fermi3DResult,
    q_frac: np.ndarray,
    *,
    fermi_energy: float | None = None,
    smearing: float = DEFAULT_LINDHARD_SMEARING,
    eta: float = DEFAULT_LINDHARD_ETA,
    energy_window: float | None = None,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Compute the bare static Lindhard polarizability :math:`\\chi_0(\\mathbf{q})` (**eV^-1**).

    Positive sign convention:
    :math:`\\chi_0(\\mathbf{q}) = -\\frac{1}{N_k} \\sum_{\\mathbf{k}, n, m} \\operatorname{Re}\\left[\\frac{f_{n,\\mathbf{k}} - f_{m,\\mathbf{k}+\\mathbf{q}}}{\\varepsilon_{n,\\mathbf{k}} - \\varepsilon_{m,\\mathbf{k}+\\mathbf{q}} + i\\eta}\\right]`.
    Uses the exact analytical limit :math:`-\\partial f / \\partial \\varepsilon = f(1-f)/(k_B T)`
    whenever :math:`|\\varepsilon_{n,\\mathbf{k}} - \\varepsilon_{m,\\mathbf{k}+\\mathbf{q}}| < 10^{-6}` eV
    so :math:`\\mathbf{q} \\to \\mathbf{0}` is completely smooth.
    """
    if smearing <= 0.0:
        raise ResponseError(f"Lindhard thermal smearing k_B T must be > 0 eV, got {smearing}.")
    if eta < 0.0:
        raise ResponseError(f"Lindhard broadening eta must be >= 0 eV, got {eta}.")
    if energy_window is not None and energy_window <= 0.0:
        raise ResponseError(f"energy_window must be > 0 eV when provided, got {energy_window}.")

    q_arr = np.asarray(q_frac, dtype=np.float64)
    if q_arr.ndim != 2 or q_arr.shape[1] != 3:
        raise ResponseError(f"q_frac must have shape (N_q, 3), got {q_arr.shape}.")

    t0 = time.perf_counter()
    ef = fermi3d.fermi_energy if fermi_energy is None else float(fermi_energy)
    e_rel = fermi3d.shifted_energies(ef)  # (nx, ny, nz, nbands)
    nx, ny, nz, nbands = e_rel.shape
    n_k = nx * ny * nz

    if energy_window is not None:
        b_min = np.min(e_rel, axis=(0, 1, 2))
        b_max = np.max(e_rel, axis=(0, 1, 2))
        sel_bands = [
            b for b in range(nbands) if b_max[b] >= -energy_window and b_min[b] <= energy_window
        ]
    else:
        sel_bands = list(range(nbands))

    n_q = q_arr.shape[0]
    if not sel_bands:
        if logger is not None:
            logger.warning(
                "No bands fall within +/- %.3f eV of E_F=%.4f eV; Lindhard chi_0(q) is identically 0.",
                energy_window or 0.0,
                ef,
            )
        return np.zeros(n_q, dtype=np.float64)

    e_sel = np.ascontiguousarray(e_rel[:, :, :, sel_bands], dtype=np.float64)
    f_sel = _fermi_dirac(e_sel, smearing)
    nb_sel = len(sel_bands)

    # Classify each selected band by its occupation range so we skip inert pairs
    # (fully-occupied <-> fully-occupied and fully-empty <-> fully-empty where f_n - f_m == 0).
    f_min = np.min(f_sel, axis=(0, 1, 2))
    f_max = np.max(f_sel, axis=(0, 1, 2))
    is_full = f_min > 1.0 - 1e-12
    is_empty = f_max < 1e-12

    # For each band n, list partner bands m where (n, m) can have nonzero f_n - f_m.
    active_partners: list[np.ndarray] = []
    total_pairs = 0
    for n in range(nb_sel):
        partners = [
            m
            for m in range(nb_sel)
            if not ((is_full[n] and is_full[m]) or (is_empty[n] and is_empty[m]))
        ]
        active_partners.append(np.asarray(partners, dtype=np.int64))
        total_pairs += len(partners)

    if total_pairs == 0:
        return np.zeros(n_q, dtype=np.float64)

    e_flat = e_sel.reshape(n_k, nb_sel)
    f_flat = f_sel.reshape(n_k, nb_sel)
    # Precompute -df/dE = f*(1-f)/kBT for exact degenerate / q->0 limit.
    inv_kbt = 1.0 / smearing
    eta_sq = eta * eta
    degen_tol = 1e-6

    chi0 = np.empty(n_q, dtype=np.float64)
    inv_nk = 1.0 / float(n_k)

    for iq in range(n_q):
        e_q = _shift_periodic_3d(e_sel, q_arr[iq]).reshape(n_k, nb_sel)
        f_q = _fermi_dirac(e_q, smearing)

        acc = 0.0
        for n in range(nb_sel):
            m_idx = active_partners[n]
            if m_idx.size == 0:
                continue
            en = e_flat[:, n : n + 1]  # (n_k, 1)
            fn = f_flat[:, n : n + 1]
            em = e_q[:, m_idx]  # (n_k, M_n)
            fm = f_q[:, m_idx]

            de = en - em
            df = fn - fm
            near = np.abs(de) < degen_tol

            # Exact limit as de -> 0: -df/dE at midpoint energy (even when eta=0).
            f_mid = 0.5 * (fn + fm)
            lim_val = (f_mid * (1.0 - f_mid)) * inv_kbt

            if eta_sq > 0.0:
                safe_de = np.where(near, 1.0, de)
                ratio = -(df * safe_de) / (safe_de * safe_de + eta_sq)
                # For intraband / exact crossings with tiny eta, preserve smooth -df/dE limit
                # only when de is truly degenerate and eta is zero; if eta > 0 keep exact limit
                # at de == 0 only when eta == 0? Actually for static Lindhard with small eta,
                # using lim_val when near ensures q=0 doesn't drop to 0 artificially.
                contrib = np.where(near, lim_val, ratio)
            else:
                safe_de = np.where(near, 1.0, de)
                contrib = np.where(near, lim_val, -df / safe_de)

            acc += float(np.sum(contrib))

        chi0[iq] = acc * inv_nk

    if logger is not None:
        logger.info(
            "Computed lindhard1D: %d q-points on %dx%dx%d mesh (%d/%d bands, %d active pairs, "
            "E_F=%.4f eV, kBT=%.4f eV, eta=%.2e eV) in %.3f s [min=%.4e, max=%.4e eV^-1].",
            n_q,
            nx,
            ny,
            nz,
            nb_sel,
            nbands,
            total_pairs,
            ef,
            smearing,
            eta,
            time.perf_counter() - t0,
            float(np.min(chi0)) if n_q else 0.0,
            float(np.max(chi0)) if n_q else 0.0,
        )
    return chi0


# ---------------------------------------------------------------------------
# Configuration, Result, and Stateful Workflow (reusing BandStructurePlotter)
# ---------------------------------------------------------------------------


@dataclass
class Response1DConfig:
    """Validated configuration for 1D nesting and bare Lindhard workflows."""

    mode: ResponseMode = "nesting"
    wout: WoutData | None = None
    spin_metadata: SpinMetadata | None = None
    hr_path: Path | None = None
    input_bxsf_path: Path | None = None
    qpath_raw: str | None = None
    qpath_segments: list[list[str]] | None = field(default=None, init=False)
    num_ticks: int | None = None
    grid: tuple[int, int, int] = DEFAULT_FERMI3D_GRID
    grid_explicit: bool = False
    fermi_energy: float | None = None
    smearing: float | None = None
    eta: float = DEFAULT_LINDHARD_ETA
    energy_window: float | None = None
    y_limits: tuple[float, float] | None = None
    tr_symm: bool | None = None
    use_sym: bool = True
    savefig: Path | None = None
    divide_by_degeneracy: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        self.validate(require_qpath=False, require_source=False)

    @property
    def effective_smearing(self) -> float:
        """Return configured smearing in **eV**, or mode-appropriate default."""
        if self.smearing is not None:
            return float(self.smearing)
        return (
            DEFAULT_NESTING_SMEARING
            if self.mode == "nesting"
            else DEFAULT_LINDHARD_SMEARING
        )

    def validate(
        self,
        *,
        require_qpath: bool = False,
        require_source: bool = True,
        has_precomputed_fermi3d: bool = False,
    ) -> None:
        """Validate mode, inputs, k-grid, q-path, broadening, and plot limits."""
        if self.mode not in ("nesting", "lindhard"):
            raise ResponseError(
                f"Invalid response mode {self.mode!r}; expected 'nesting' or 'lindhard'."
            )

        if (
            require_source
            and not has_precomputed_fermi3d
            and self.hr_path is None
            and self.input_bxsf_path is None
        ):
            raise ResponseError(
                "One of --hr (seedname_hr.dat) or --in-bxsf (.bxsf) must be provided "
                "(or pass a precomputed Fermi3DResult to Response1DWorkflow)."
            )

        if self.qpath_raw is not None and self.qpath_raw.strip():
            try:
                self.qpath_segments = parse_kpath_spec(self.qpath_raw)
            except BandsError as exc:
                raise ResponseError(str(exc)) from exc
        else:
            self.qpath_segments = None
            if require_qpath:
                raise ResponseError(
                    "A high-symmetry q-point path (--qpath / --kpath) is required "
                    "(e.g. --qpath 'G-X-M')."
                )

        if self.num_ticks is not None and self.num_ticks < 2:
            raise ResponseError(
                f"Invalid --nticks ({self.num_ticks}): must be >= 2."
            )

        if len(self.grid) != 3 or any(n < 3 for n in self.grid):
            raise ResponseError(
                f"Invalid 3D grid {self.grid!r}: expected three integers >= 3."
            )

        if self.smearing is not None and self.smearing <= 0.0:
            raise ResponseError(
                f"Invalid smearing ({self.smearing} eV): must be strictly positive."
            )

        if self.eta < 0.0:
            raise ResponseError(f"Invalid eta ({self.eta} eV): must be >= 0.")

        if self.energy_window is not None and self.energy_window <= 0.0:
            raise ResponseError(
                f"Invalid energy_window ({self.energy_window} eV): must be > 0."
            )

        if self.y_limits is not None and self.y_limits[0] >= self.y_limits[1]:
            raise ResponseError(
                f"Invalid y-limits {self.y_limits}: YMIN must be strictly less than YMAX."
            )


@dataclass
class Response1DResult:
    """Calculated 1D nesting :math:`\\xi(\\mathbf{q})` or Lindhard :math:`\\chi_0(\\mathbf{q})` curve."""

    mode: ResponseMode
    q_frac: np.ndarray
    q_cart: np.ndarray
    q_dist: np.ndarray
    values: np.ndarray
    fermi_energy: float
    smearing: float
    eta: float
    grid: tuple[int, int, int]
    tick_positions: list[float]
    tick_labels: list[str]
    segment_slices: list[slice]

    def to_band_result(self) -> BandStructureResult:
        """Wrap ``values`` as a single-band :class:`BandStructureResult` for :class:`BandStructurePlotter`."""
        return BandStructureResult(
            k_frac=self.q_frac,
            k_cart=self.q_cart,
            k_dist=self.q_dist,
            energies=self.values[:, np.newaxis],
            fermi_energy=0.0,
            fermi_energy_known=False,
            tick_positions=self.tick_positions,
            tick_labels=self.tick_labels,
            segment_slices=self.segment_slices,
        )


class Response1DWorkflow:
    """Stateful 1D bare nesting / bare Lindhard workflow reusing ``Fermi3DWorkflow`` and ``BandStructurePlotter``.

    Separates 3D dispersion loading/calculation from 1D :math:`\\mathbf{q}`-path
    evaluation and Matplotlib plotting so users can sweep ``qpath``, ``smearing``,
    or ``fermi_energy`` without re-diagonalizing the 3D Fermi surface.

    Example::

        wf = Response1DWorkflow(config)
        wf.run(qpath="Gamma-Y2-C2-Z-G", smearing=0.05)
        fig, ax = wf.plot(show=False)
    """

    def __init__(
        self,
        config: Response1DConfig,
        *,
        hr: HRData | None = None,
        fermi3d_result: Fermi3DResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.validate(
            require_qpath=False,
            has_precomputed_fermi3d=(fermi3d_result is not None),
        )
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)
        self.hr: HRData | None = hr
        self.fermi3d_result: Fermi3DResult | None = fermi3d_result
        self._precomputed_fermi3d: bool = fermi3d_result is not None
        self.resolved_qpath: ResolvedKPath | None = None
        self.result: Response1DResult | None = None
        self._fermi3d_params: tuple[tuple[int, int, int], bool | None, bool] | None = None

        if self.hr is None and self.config.hr_path is not None and not self._precomputed_fermi3d:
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

        if self.fermi3d_result is not None:
            self.logger.info(
                "Using precomputed Fermi3DResult (%dx%dx%d grid, %d bands).",
                *self.fermi3d_result.grid,
                self.fermi3d_result.energies.shape[3],
            )
        elif self.config.input_bxsf_path is not None:
            try:
                self.fermi3d_result = read_bxsf(
                    self.config.input_bxsf_path,
                    verbosity=self.config.verbosity,
                    logger=self.logger,
                )
                validate_bxsf_consistency(
                    self.fermi3d_result,
                    bxsf_path=self.config.input_bxsf_path,
                    hr=self.hr,
                    wout=self.config.wout,
                    expected_grid=self.config.grid if self.config.grid_explicit else None,
                    expected_fermi_energy=self.config.fermi_energy,
                    logger=self.logger,
                )
            except Fermi3DError as exc:
                raise ResponseError(str(exc)) from exc

    def _ensure_fermi3d_result(self) -> Fermi3DResult:
        """Populate or reuse ``self.fermi3d_result`` (diagonalizing via ``Fermi3DWorkflow`` only when needed)."""
        desired = (self.config.grid, self.config.tr_symm, self.config.use_sym)
        if self.fermi3d_result is not None and (
            self._precomputed_fermi3d
            or self.config.input_bxsf_path is not None
            or self.hr is None
            or self._fermi3d_params == desired
        ):
            return self.fermi3d_result

        assert self.config.hr_path is not None
        f3d_cfg = Fermi3DConfig(
            wout=self.config.wout,
            spin_metadata=self.config.spin_metadata,
            hr_path=self.config.hr_path,
            grid=self.config.grid,
            fermi_energy=self.config.fermi_energy,
            tr_symm=self.config.tr_symm,
            use_sym=self.config.use_sym,
            divide_by_degeneracy=self.config.divide_by_degeneracy,
            verbosity=self.config.verbosity,
        )
        try:
            f3d_wf = Fermi3DWorkflow(f3d_cfg, hr=self.hr, logger=self.logger)
            self.fermi3d_result = f3d_wf.run(
                grid=self.config.grid,
                keep_eigenvectors=False,
                tr_symm=self.config.tr_symm,
                use_sym=self.config.use_sym,
            )
        except Fermi3DError as exc:
            raise ResponseError(str(exc)) from exc
        self._fermi3d_params = desired
        return self.fermi3d_result

    def run(
        self,
        *,
        qpath: str | Sequence[str] | None = None,
        num_ticks: int | None = None,
        fermi_energy: float | None = None,
        smearing: float | None = None,
        eta: float | None = None,
        energy_window: float | None = _UNSET,
        grid: tuple[int, int, int] | None = None,
        tr_symm: bool | None = _UNSET,
        use_sym: bool = _UNSET,
    ) -> Response1DResult:
        """Evaluate 1D nesting :math:`\\xi(\\mathbf{q})` or bare Lindhard :math:`\\chi_0(\\mathbf{q})`."""
        if qpath is not None:
            self.config.qpath_raw = qpath if isinstance(qpath, str) else " ".join(qpath)
        if num_ticks is not None:
            self.config.num_ticks = int(num_ticks)
        if fermi_energy is not None:
            self.config.fermi_energy = float(fermi_energy)
        if smearing is not None:
            self.config.smearing = float(smearing)
        if eta is not None:
            self.config.eta = float(eta)
        if energy_window is not _UNSET:
            self.config.energy_window = energy_window
        if grid is not None:
            self.config.grid = (int(grid[0]), int(grid[1]), int(grid[2]))
        if tr_symm is not _UNSET:
            self.config.tr_symm = tr_symm
        if use_sym is not _UNSET:
            self.config.use_sym = bool(use_sym)

        self.config.validate(
            require_qpath=True,
            has_precomputed_fermi3d=(self.fermi3d_result is not None),
        )
        assert self.config.qpath_segments is not None

        if self.config.wout is None:
            raise ResponseError(
                "A parsed .wout file (crystal lattice and atoms) is required to resolve "
                "high-symmetry q-points with seekpath; provide --wout or run in a directory "
                "containing a .wout file."
            )

        try:
            self.resolved_qpath = resolve_kpath_with_seekpath(
                self.config.wout,
                self.config.qpath_segments,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )
            nticks = (
                self.config.num_ticks
                if self.config.num_ticks is not None
                else DEFAULT_NUM_TICKS
            )
            q_frac, q_cart, q_dist, tick_pos, tick_lbl, seg_slices = build_kpath_mesh(
                self.resolved_qpath,
                num_ticks=nticks,
            )
        except BandsError as exc:
            raise ResponseError(str(exc)) from exc

        f3d = self._ensure_fermi3d_result()
        ef = (
            float(self.config.fermi_energy)
            if self.config.fermi_energy is not None
            else f3d.fermi_energy
        )
        eff_smearing = self.config.effective_smearing

        if self.config.mode == "nesting":
            values = compute_nesting_1d(
                f3d,
                q_frac,
                fermi_energy=ef,
                smearing=eff_smearing,
                logger=self.logger,
            )
        else:
            values = compute_lindhard_1d(
                f3d,
                q_frac,
                fermi_energy=ef,
                smearing=eff_smearing,
                eta=self.config.eta,
                energy_window=self.config.energy_window,
                logger=self.logger,
            )

        self.result = Response1DResult(
            mode=self.config.mode,
            q_frac=q_frac,
            q_cart=q_cart,
            q_dist=q_dist,
            values=values,
            fermi_energy=ef,
            smearing=eff_smearing,
            eta=self.config.eta,
            grid=f3d.grid,
            tick_positions=tick_pos,
            tick_labels=tick_lbl,
            segment_slices=seg_slices,
        )
        return self.result

    def plot(
        self,
        *,
        y_limits: tuple[float, float] | None = None,
        savefig: str | Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Plot the 1D response curve by reusing :class:`BandStructurePlotter` with a single band."""
        if self.result is None:
            raise ResponseError("Response1DWorkflow.run() must be called before plot().")

        ylim = y_limits if y_limits is not None else self.config.y_limits
        if ylim is not None and ylim[0] >= ylim[1]:
            raise ResponseError(
                f"Invalid y-limits {ylim}: YMIN must be strictly less than YMAX."
            )
        if ylim is None:
            vmax = float(np.max(self.result.values)) if self.result.values.size else 1.0
            vmin = float(np.min(self.result.values)) if self.result.values.size else 0.0
            lo = min(0.0, vmin * 1.05)
            hi = vmax * 1.08 if vmax > lo else lo + 1.0
            ylim = (lo, hi)

        out_path = Path(savefig) if savefig is not None else self.config.savefig
        band_res = self.result.to_band_result()
        # Construct a lightweight BandPlotConfig strictly for BandStructurePlotter reuse.
        pseudo_cfg = BandPlotConfig(
            wout=self.config.wout,
            hr_path=self.config.hr_path or Path("response1D_placeholder"),
            energy_limits=ylim,
            savefig=None,
            verbosity=self.config.verbosity,
        )
        plotter = BandStructurePlotter(
            band_res,
            pseudo_cfg,
            wout=self.config.wout,
            resolved_kpath=self.resolved_qpath,
            logger=self.logger,
        )
        fig, ax = plotter.simplePlot(
            energy_limits=ylim,
            savefig=None,
            show=False,
            block=False,
        )

        # Customize labels and title for nesting / Lindhard physics.
        nx, ny, nz = self.result.grid
        ax.set_xlabel(r"Wavevector $\mathbf{q}$")
        if self.result.mode == "nesting":
            ax.set_ylabel(r"Bare nesting $\xi(\mathbf{q})$ ($\mathrm{eV}^{-2}$)")
            ax.set_title(
                rf"Fermi-Surface Nesting ({nx}$\times${ny}$\times${nz}, "
                rf"$E_F={self.result.fermi_energy:.4f}$ eV, $\sigma={self.result.smearing:.3f}$ eV)"
            )
        else:
            ax.set_ylabel(r"Bare Lindhard $\chi_0(\mathbf{q})$ ($\mathrm{eV}^{-1}$)")
            ax.set_title(
                rf"Bare Lindhard Polarizability ({nx}$\times${ny}$\times${nz}, "
                rf"$E_F={self.result.fermi_energy:.4f}$ eV, $k_B T={self.result.smearing:.3f}$ eV)"
            )

        fig.tight_layout()
        plotter._finalize_figure(fig, savefig=out_path, show=show, block=block)
        return fig, ax


class Nesting1DWorkflow(Response1DWorkflow):
    """Convenience subclass of :class:`Response1DWorkflow` pinned to ``mode="nesting"``."""

    def __init__(
        self,
        config: Response1DConfig,
        *,
        hr: HRData | None = None,
        fermi3d_result: Fermi3DResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.mode = "nesting"
        super().__init__(config, hr=hr, fermi3d_result=fermi3d_result, logger=logger)


class Lindhard1DWorkflow(Response1DWorkflow):
    """Convenience subclass of :class:`Response1DWorkflow` pinned to ``mode="lindhard"``."""

    def __init__(
        self,
        config: Response1DConfig,
        *,
        hr: HRData | None = None,
        fermi3d_result: Fermi3DResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.mode = "lindhard"
        super().__init__(config, hr=hr, fermi3d_result=fermi3d_result, logger=logger)


# ---------------------------------------------------------------------------
# 2D Bare Nesting & Bare Lindhard Workflow (nesting2D / lindhard2D)
# ---------------------------------------------------------------------------


def _points_in_convex_polygon_with_margin(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    polygon_ccw: np.ndarray,
    *,
    margin: float = 0.0,
) -> np.ndarray:
    """Return boolean mask of 2D grid points within ``margin`` of a CCW convex polygon."""
    pts = np.stack([x_grid, y_grid], axis=-1)  # (ny, nx, 2)
    mask = np.ones(x_grid.shape, dtype=bool)
    m = polygon_ccw.shape[0]
    for i in range(m):
        p1 = polygon_ccw[i]
        p2 = polygon_ccw[(i + 1) % m]
        edge = p2 - p1
        edge_len = float(np.hypot(edge[0], edge[1]))
        if edge_len < 1e-12:
            continue
        # Outward unit normal for CCW edge (dx, dy) is (dy, -dx) / len.
        n_out = np.array([edge[1] / edge_len, -edge[0] / edge_len], dtype=np.float64)
        signed = (pts[..., 0] - p1[0]) * n_out[0] + (pts[..., 1] - p1[1]) * n_out[1]
        mask &= signed <= margin
    return mask


@dataclass
class Response2DConfig:
    """Validated configuration for 2D bare nesting and bare Lindhard workflows."""

    mode: ResponseMode = "nesting"
    wout: WoutData | None = None
    spin_metadata: SpinMetadata | None = None
    hr_path: Path | None = None
    input_bxsf_path: Path | None = None
    fixed_axis: FixedAxis = "kz"
    fixed_value: float = 0.0
    gamma_centered: bool = False
    bz: bool = False
    qgrid: tuple[int, int] = DEFAULT_RESPONSE2D_QGRID
    grid: tuple[int, int, int] = DEFAULT_FERMI3D_GRID
    grid_explicit: bool = False
    fermi_energy: float | None = None
    smearing: float | None = None
    eta: float = DEFAULT_LINDHARD_ETA
    energy_window: float | None = None
    colormap: str | None = None
    vmax: float | None = None
    tr_symm: bool | None = None
    use_sym: bool = True
    savefig: Path | None = None
    divide_by_degeneracy: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        self.validate(require_source=False)

    @property
    def effective_smearing(self) -> float:
        """Return configured smearing in **eV**, or mode-appropriate default."""
        if self.smearing is not None:
            return float(self.smearing)
        return (
            DEFAULT_NESTING_SMEARING
            if self.mode == "nesting"
            else DEFAULT_LINDHARD_SMEARING
        )

    def validate(
        self,
        *,
        require_source: bool = True,
        has_precomputed_fermi3d: bool = False,
    ) -> None:
        """Validate mode, inputs, plane selection, k/q grids, broadening, and vmax."""
        if self.mode not in ("nesting", "lindhard"):
            raise ResponseError(
                f"Invalid response mode {self.mode!r}; expected 'nesting' or 'lindhard'."
            )
        if (
            require_source
            and not has_precomputed_fermi3d
            and self.hr_path is None
            and self.input_bxsf_path is None
        ):
            raise ResponseError(
                "One of --hr (seedname_hr.dat) or --in-bxsf (.bxsf) must be provided "
                "(or pass a precomputed Fermi3DResult to Response2DWorkflow)."
            )
        if self.fixed_axis not in _AXIS_INDEX:
            raise ResponseError(
                f"Invalid fixed_axis {self.fixed_axis!r}; expected one of 'kx', 'ky', 'kz'."
            )
        if len(self.qgrid) != 2 or self.qgrid[0] < 3 or self.qgrid[1] < 3:
            raise ResponseError(
                f"Invalid 2D q-grid {self.qgrid!r}: expected two integers >= 3."
            )
        if len(self.grid) != 3 or any(n < 3 for n in self.grid):
            raise ResponseError(
                f"Invalid 3D k-grid {self.grid!r}: expected three integers >= 3."
            )
        if self.smearing is not None and self.smearing <= 0.0:
            raise ResponseError(
                f"Invalid smearing ({self.smearing} eV): must be strictly positive."
            )
        if self.eta < 0.0:
            raise ResponseError(f"Invalid eta ({self.eta} eV): must be >= 0.")
        if self.energy_window is not None and self.energy_window <= 0.0:
            raise ResponseError(
                f"Invalid energy_window ({self.energy_window} eV): must be > 0."
            )
        if self.vmax is not None and self.vmax <= 0.0:
            raise ResponseError(
                f"Invalid --vmax ({self.vmax}): must be strictly positive (minimum is always 0)."
            )


@dataclass
class Response2DResult:
    """Calculated 2D nesting :math:`\\xi(\\mathbf{q})` or Lindhard :math:`\\chi_0(\\mathbf{q})` map."""

    mode: ResponseMode
    x_1d: np.ndarray
    y_1d: np.ndarray
    x_grid: np.ndarray
    y_grid: np.ndarray
    q_frac_grid: np.ndarray
    values: np.ndarray
    fermi_energy: float
    smearing: float
    eta: float
    kgrid: tuple[int, int, int]
    qgrid: tuple[int, int]
    fixed_axis: FixedAxis
    fixed_value: float
    x_label: str
    y_label: str
    bz: bool
    gamma_centered: bool
    bz_polygon: np.ndarray | None = None
    n_q_active: int = 0
    n_q_ibz: int = 0


class Response2DPlotter:
    """Matplotlib 2D colormap renderer for ``nesting2D`` and ``lindhard2D``."""

    def __init__(
        self,
        result: Response2DResult,
        config: Response2DConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.result = result
        self.config = config
        self.wout = wout if wout is not None else config.wout
        self.logger = configure_logging(config.verbosity, logger=logger)

    def _log_lattice_orthogonality(self, *, ortho_tol: float = 1e-4) -> None:
        """Log real/reciprocal lattices and whether the held-constant axis is orthogonal."""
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

        q_axis_name = res.fixed_axis.replace("k", "q")
        self.logger.log(
            level,
            "Constant reciprocal vector b_%d (%s=%.4f) is %s to the in-plane vectors: "
            "angle(b_%d, b_%d)=%.2f deg, angle(b_%d, b_%d)=%.2f deg.",
            fixed_idx + 1,
            q_axis_name,
            res.fixed_value,
            "orthogonal" if is_orthogonal else "NON-orthogonal",
            fixed_idx + 1,
            i1 + 1,
            ang1,
            fixed_idx + 1,
            i2 + 1,
            ang2,
        )

    def plot(
        self,
        *,
        colormap: str | None = None,
        vmax: float | None = None,
        savefig: Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Render the 2D response heatmap with ``vmin = 0.0`` and optional ``vmax``."""
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from matplotlib.patches import Polygon

        self._log_lattice_orthogonality()

        cmap_name = (
            colormap
            if colormap is not None
            else (self.config.colormap if self.config.colormap is not None else DEFAULT_COLORMAP)
        )
        if cmap_name not in mpl.colormaps:
            raise ResponseError(
                f"Unknown matplotlib colormap {cmap_name!r}. "
                "Use a valid matplotlib colormap name (e.g. 'viridis', 'plasma', 'inferno', 'jet')."
            )

        res = self.result
        eff_vmax = vmax if vmax is not None else self.config.vmax
        if eff_vmax is not None and eff_vmax <= 0.0:
            raise ResponseError(
                f"Invalid vmax ({eff_vmax}): must be > 0 (minimum is always 0.0)."
            )

        finite_vals = res.values[np.isfinite(res.values)]
        if eff_vmax is None:
            eff_vmax = float(np.max(finite_vals)) if finite_vals.size else 1.0
            if eff_vmax <= 1e-12:
                eff_vmax = 1.0

        out_path = savefig if savefig is not None else self.config.savefig
        cmap = mpl.colormaps[cmap_name]
        norm = Normalize(vmin=0.0, vmax=float(eff_vmax), clip=True)

        fig, ax = plt.subplots(figsize=(6.8, 6.0))
        mesh = ax.pcolormesh(
            res.x_grid,
            res.y_grid,
            res.values,
            cmap=cmap,
            norm=norm,
            shading="auto",
        )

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
            mesh.set_clip_path(bz_patch)
            mins = np.min(res.bz_polygon, axis=0)
            maxs = np.max(res.bz_polygon, axis=0)
            pad = 0.08 * max(float(maxs[0] - mins[0]), float(maxs[1] - mins[1]))
            ax.set_xlim(float(mins[0]) - pad, float(maxs[0]) + pad)
            ax.set_ylim(float(mins[1]) - pad, float(maxs[1]) + pad)
            ax.set_aspect("equal", adjustable="box")
        else:
            ax.set_xlim(float(res.x_1d[0]), float(res.x_1d[-1]))
            ax.set_ylim(float(res.y_1d[0]), float(res.y_1d[-1]))
            ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(res.x_label)
        ax.set_ylabel(res.y_label)
        ax.tick_params(direction="in", top=True, right=True)

        q_axis_label = res.fixed_axis.replace("k", "q")
        plane_desc = f"{q_axis_label}={res.fixed_value:g}"
        if res.bz:
            plane_desc += ", 1st BZ"
        elif res.gamma_centered:
            plane_desc += r", $\Gamma$-centered"

        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        if res.mode == "nesting":
            cbar.set_label(r"Bare nesting $\xi(\mathbf{q})$ ($\mathrm{eV}^{-2}$)")
            ax.set_title(
                rf"2D Nesting ({plane_desc}, $E_F={res.fermi_energy:.4f}$ eV, "
                rf"$\sigma={res.smearing:.3f}$ eV)"
            )
        else:
            cbar.set_label(r"Bare Lindhard $\chi_0(\mathbf{q})$ ($\mathrm{eV}^{-1}$)")
            ax.set_title(
                rf"2D Bare Lindhard ({plane_desc}, $E_F={res.fermi_energy:.4f}$ eV, "
                rf"$k_B T={res.smearing:.3f}$ eV)"
            )

        fig.tight_layout()
        self.logger.info(
            "Prepared %s2D plot (qgrid=%s, bz=%s, gamma=%s, cmap=%s, vmin=0.0, vmax=%.4g).",
            res.mode,
            res.qgrid,
            res.bz,
            res.gamma_centered,
            cmap_name,
            float(eff_vmax),
        )

        if out_path is not None:
            out_file = Path(out_path)
            if out_file.parent and not out_file.parent.exists():
                out_file.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_file, dpi=300, bbox_inches="tight")
            self.logger.info("Saved 2D response figure to: %s", out_file)
            plt.close(fig)
            return fig, ax

        if show:
            fig.show()
            if block:
                plt.show(block=True)
        return fig, ax


class Response2DWorkflow:
    """Stateful 2D bare nesting / bare Lindhard workflow with 2D ``q``-mesh symmetry reduction.

    Example::

        wf = Nesting2DWorkflow(config)
        wf.run(fixed_axis="ky", fixed_value=0.0, bz=True, qgrid=(51, 51))
        fig, ax = wf.plot(colormap="inferno", vmax=10.0, show=False)
    """

    def __init__(
        self,
        config: Response2DConfig,
        *,
        hr: HRData | None = None,
        fermi3d_result: Fermi3DResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.validate(has_precomputed_fermi3d=(fermi3d_result is not None))
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)
        self.hr: HRData | None = hr
        self.fermi3d_result: Fermi3DResult | None = fermi3d_result
        self._precomputed_fermi3d: bool = fermi3d_result is not None
        self.result: Response2DResult | None = None
        self._fermi3d_params: tuple[tuple[int, int, int], bool | None, bool] | None = None

        if self.hr is None and self.config.hr_path is not None and not self._precomputed_fermi3d:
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

        if self.fermi3d_result is not None:
            self.logger.info(
                "Using precomputed Fermi3DResult (%dx%dx%d grid, %d bands).",
                *self.fermi3d_result.grid,
                self.fermi3d_result.energies.shape[3],
            )
        elif self.config.input_bxsf_path is not None:
            try:
                self.fermi3d_result = read_bxsf(
                    self.config.input_bxsf_path,
                    verbosity=self.config.verbosity,
                    logger=self.logger,
                )
                validate_bxsf_consistency(
                    self.fermi3d_result,
                    bxsf_path=self.config.input_bxsf_path,
                    hr=self.hr,
                    wout=self.config.wout,
                    expected_grid=self.config.grid if self.config.grid_explicit else None,
                    expected_fermi_energy=self.config.fermi_energy,
                    logger=self.logger,
                )
            except Fermi3DError as exc:
                raise ResponseError(str(exc)) from exc

    def _ensure_fermi3d_result(self) -> Fermi3DResult:
        """Populate or reuse ``self.fermi3d_result`` without unnecessary re-diagonalization."""
        desired = (self.config.grid, self.config.tr_symm, self.config.use_sym)
        if self.fermi3d_result is not None and (
            self._precomputed_fermi3d
            or self.config.input_bxsf_path is not None
            or self.hr is None
            or self._fermi3d_params == desired
        ):
            return self.fermi3d_result

        assert self.config.hr_path is not None
        f3d_cfg = Fermi3DConfig(
            wout=self.config.wout,
            spin_metadata=self.config.spin_metadata,
            hr_path=self.config.hr_path,
            grid=self.config.grid,
            fermi_energy=self.config.fermi_energy,
            tr_symm=self.config.tr_symm,
            use_sym=self.config.use_sym,
            divide_by_degeneracy=self.config.divide_by_degeneracy,
            verbosity=self.config.verbosity,
        )
        try:
            f3d_wf = Fermi3DWorkflow(f3d_cfg, hr=self.hr, logger=self.logger)
            self.fermi3d_result = f3d_wf.run(
                grid=self.config.grid,
                keep_eigenvectors=False,
                tr_symm=self.config.tr_symm,
                use_sym=self.config.use_sym,
            )
        except Fermi3DError as exc:
            raise ResponseError(str(exc)) from exc
        self._fermi3d_params = desired
        return self.fermi3d_result

    def _extract_lattice_for_bz(self, f3d: Fermi3DResult) -> np.ndarray:
        if self.config.wout is not None and self.config.wout.lattice_vectors is not None:
            return np.asarray(self.config.wout.lattice_vectors, dtype=np.float64)
        if f3d.recip_vectors is not None:
            return 2.0 * np.pi * np.linalg.inv(f3d.recip_vectors).T
        raise ResponseError(
            "A parsed .wout file (or .bxsf reciprocal lattice) is required for --bz; "
            "provide --wout or run inside a directory containing a .wout file."
        )

    def run(
        self,
        *,
        fixed_axis: FixedAxis | None = None,
        fixed_value: float | None = None,
        gamma_centered: bool | None = None,
        bz: bool | None = None,
        qgrid: tuple[int, int] | None = None,
        fermi_energy: float | None = None,
        smearing: float | None = None,
        eta: float | None = None,
        energy_window: float | None = _UNSET,
        grid: tuple[int, int, int] | None = None,
        tr_symm: bool | None = _UNSET,
        use_sym: bool = _UNSET,
    ) -> Response2DResult:
        """Build the 2D ``q``-plane, reduce ``q``-points by symmetry, and evaluate ``xi(q)`` or ``chi_0(q)``."""
        if fixed_axis is not None:
            self.config.fixed_axis = fixed_axis
        if fixed_value is not None:
            self.config.fixed_value = float(fixed_value)
        if gamma_centered is not None:
            self.config.gamma_centered = bool(gamma_centered)
        if bz is not None:
            self.config.bz = bool(bz)
        if qgrid is not None:
            self.config.qgrid = (int(qgrid[0]), int(qgrid[1]))
        if fermi_energy is not None:
            self.config.fermi_energy = float(fermi_energy)
        if smearing is not None:
            self.config.smearing = float(smearing)
        if eta is not None:
            self.config.eta = float(eta)
        if energy_window is not _UNSET:
            self.config.energy_window = energy_window
        if grid is not None:
            self.config.grid = (int(grid[0]), int(grid[1]), int(grid[2]))
        if tr_symm is not _UNSET:
            self.config.tr_symm = tr_symm
        if use_sym is not _UNSET:
            self.config.use_sym = bool(use_sym)

        self.config.validate(has_precomputed_fermi3d=(self.fermi3d_result is not None))
        f3d = self._ensure_fermi3d_result()

        nqx, nqy = self.config.qgrid
        axis = self.config.fixed_axis
        val = self.config.fixed_value
        fixed_idx = _AXIS_INDEX[axis]
        (i1, name1), (i2, name2) = _FREE_AXES[axis]
        qname1 = name1.replace("k", "q")
        qname2 = name2.replace("k", "q")

        bz_polygon: np.ndarray | None = None
        active_mask: np.ndarray | None = None

        if self.config.bz:
            cell = self._extract_lattice_for_bz(f3d)
            try:
                bz_polygon, origin_cart, e1, e2 = compute_bz_slice_polygon(
                    cell,
                    fixed_axis=axis,
                    fixed_value=val,
                )
            except Fermi2DError as exc:
                raise ResponseError(str(exc)) from exc

            xmin, ymin = np.min(bz_polygon, axis=0)
            xmax, ymax = np.max(bz_polygon, axis=0)
            pad_x = 0.03 * (xmax - xmin)
            pad_y = 0.03 * (ymax - ymin)
            x_1d = np.linspace(xmin - pad_x, xmax + pad_x, nqx, dtype=np.float64)
            y_1d = np.linspace(ymin - pad_y, ymax + pad_y, nqy, dtype=np.float64)
            x_grid, y_grid = np.meshgrid(x_1d, y_1d, indexing="xy")

            q_cart = (
                origin_cart[np.newaxis, np.newaxis, :]
                + x_grid[:, :, np.newaxis] * e1[np.newaxis, np.newaxis, :]
                + y_grid[:, :, np.newaxis] * e2[np.newaxis, np.newaxis, :]
            )
            q_frac_grid = (q_cart @ cell.T) / (2.0 * np.pi)

            # Cull exterior points beyond a 1-cell border margin so pcolormesh edges stay crisp under clip_path.
            dx = float(x_1d[1] - x_1d[0])
            dy = float(y_1d[1] - y_1d[0])
            active_mask = _points_in_convex_polygon_with_margin(
                x_grid,
                y_grid,
                bz_polygon,
                margin=1.25 * float(np.hypot(dx, dy)),
            )
            x_label = r"$q_u\ (\mathrm{\AA}^{-1})$"
            y_label = r"$q_v\ (\mathrm{\AA}^{-1})$"
            eff_gamma = True
        else:
            lo, hi = (-0.5, 0.5) if self.config.gamma_centered else (0.0, 1.0)
            x_1d = np.linspace(lo, hi, nqx, dtype=np.float64)
            y_1d = np.linspace(lo, hi, nqy, dtype=np.float64)
            x_grid, y_grid = np.meshgrid(x_1d, y_1d, indexing="xy")
            q_frac_grid = np.empty((nqy, nqx, 3), dtype=np.float64)
            q_frac_grid[:, :, fixed_idx] = val
            q_frac_grid[:, :, i1] = x_grid
            q_frac_grid[:, :, i2] = y_grid
            x_label = f"${qname1}$ (frac.)"
            y_label = f"${qname2}$ (frac.)"
            eff_gamma = self.config.gamma_centered

        # Reuse Symmetry (crystal easy ops + exact q <-> -q inversion) to reduce 2D q-points.
        sym = f3d.symmetry
        if (
            sym is None
            or sym.use_sym_requested != self.config.use_sym
            or sym.tr_symm_requested != self.config.tr_symm
        ):
            sym = Symmetry(
                self.hr,
                wout=self.config.wout,
                tr_symm=self.config.tr_symm,
                use_sym=self.config.use_sym,
                verbosity=self.config.verbosity,
                logger=self.logger,
            )

        try:
            q_ibz_frac = sym.reduce_points(
                q_frac_grid,
                active_mask=active_mask,
                always_even_inversion=True,
            )
        except SymmetryError as exc:
            raise ResponseError(str(exc)) from exc

        ef = (
            float(self.config.fermi_energy)
            if self.config.fermi_energy is not None
            else f3d.fermi_energy
        )
        eff_smearing = self.config.effective_smearing

        if self.config.mode == "nesting":
            vals_ibz = compute_nesting_1d(
                f3d,
                q_ibz_frac,
                fermi_energy=ef,
                smearing=eff_smearing,
                logger=self.logger,
            )
        else:
            vals_ibz = compute_lindhard_1d(
                f3d,
                q_ibz_frac,
                fermi_energy=ef,
                smearing=eff_smearing,
                eta=self.config.eta,
                energy_window=self.config.energy_window,
                logger=self.logger,
            )

        values_2d = sym.unpack_points(vals_ibz, fill_value=float("nan"))
        n_active = int(np.sum(active_mask)) if active_mask is not None else int(nqx * nqy)

        self.result = Response2DResult(
            mode=self.config.mode,
            x_1d=x_1d,
            y_1d=y_1d,
            x_grid=x_grid,
            y_grid=y_grid,
            q_frac_grid=q_frac_grid,
            values=values_2d,
            fermi_energy=ef,
            smearing=eff_smearing,
            eta=self.config.eta,
            kgrid=f3d.grid,
            qgrid=(nqx, nqy),
            fixed_axis=axis,
            fixed_value=val,
            x_label=x_label,
            y_label=y_label,
            bz=self.config.bz,
            gamma_centered=eff_gamma,
            bz_polygon=bz_polygon,
            n_q_active=n_active,
            n_q_ibz=int(q_ibz_frac.shape[0]),
        )
        return self.result

    def plot(
        self,
        *,
        colormap: str | None = None,
        vmax: float | None = None,
        savefig: str | Path | None = None,
        show: bool = True,
        block: bool = False,
    ) -> tuple[Figure, Axes]:
        """Plot the 2D response heatmap (``vmin=0.0``, optional ``vmax``) without re-computing."""
        if self.result is None:
            raise ResponseError("Response2DWorkflow.run() must be called before plot().")
        plotter = Response2DPlotter(
            self.result,
            self.config,
            wout=self.config.wout,
            logger=self.logger,
        )
        out_path = Path(savefig) if savefig is not None else None
        return plotter.plot(
            colormap=colormap,
            vmax=vmax,
            savefig=out_path,
            show=show,
            block=block,
        )


class Nesting2DWorkflow(Response2DWorkflow):
    """Convenience subclass of :class:`Response2DWorkflow` pinned to ``mode="nesting"``."""

    def __init__(
        self,
        config: Response2DConfig,
        *,
        hr: HRData | None = None,
        fermi3d_result: Fermi3DResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.mode = "nesting"
        super().__init__(config, hr=hr, fermi3d_result=fermi3d_result, logger=logger)


class Lindhard2DWorkflow(Response2DWorkflow):
    """Convenience subclass of :class:`Response2DWorkflow` pinned to ``mode="lindhard"``."""

    def __init__(
        self,
        config: Response2DConfig,
        *,
        hr: HRData | None = None,
        fermi3d_result: Fermi3DResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        config.mode = "lindhard"
        super().__init__(config, hr=hr, fermi3d_result=fermi3d_result, logger=logger)
