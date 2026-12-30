"""Wannier90 I/O parsers and tight-binding Hamiltonian loaders.

All physical quantities returned by this module are normalized to canonical
units unless explicitly documented otherwise:

- Lengths (lattice vectors, atomic Cartesian coordinates, Wannier centres): **Å**
- Reciprocal-space vectors (Wannier90 :math:`2\\pi` convention): **Å^-1**
- Wannier spreads and spread decompositions (:math:`\\Omega_I, \\Omega_D, \\Omega_{OD}, \\Omega_{\\text{Total}}`): **Å^2**
- Unit-cell volume: **Å^3**
- Energies and tight-binding hoppings: **eV**

Any Bohr-based values encountered in Wannier90 ``seedname.wout`` files are
converted automatically using CODATA ``BOHR_TO_ANG = 0.529177210903`` Å/Bohr.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TextIO

import numpy as np

# ---------------------------------------------------------------------------
# Physical unit conversion constants (CODATA 2018)
# ---------------------------------------------------------------------------

BOHR_TO_ANG: float = 0.529177210903
"""Conversion factor from Bohr radii to Angstroms (Å / Bohr)."""

HARTREE_TO_EV: float = 27.211386245988
"""Conversion factor from Hartree to electron-volts (eV / Ha)."""

# Floating-point token pattern supporting optional sign and Fortran D/d exponents.
_FLOAT_RE: str = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?"

_DEFAULT_LOGGER_NAME = "qm_wannier.io"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class QMWannierIOError(Exception):
    """Base exception for all I/O and parsing errors in ``qm_wannier.io``."""


class WoutParseError(QMWannierIOError):
    """Raised when parsing ``seedname.wout`` fails in strict mode or fatally."""


class WoutConflictError(WoutParseError):
    """Raised when multiple ``.wout`` files describe different physical systems."""


class WinParseError(QMWannierIOError):
    """Raised when parsing ``seedname.win`` fails in strict mode or fatally."""


class VaspParseError(QMWannierIOError):
    """Raised when parsing a VASP file (e.g., ``OUTCAR``) fails in strict mode or fatally."""


class HRDatParseError(QMWannierIOError):
    """Raised when ``seedname_hr.dat`` is malformed, truncated, or inconsistent."""


# ---------------------------------------------------------------------------
# Logging and CLI verbosity helpers (-q / default / -v / -vv)
# ---------------------------------------------------------------------------


def resolve_log_level(verbosity: int = 0) -> int:
    """Map an integer verbosity level to a standard ``logging`` level.

    Mapping:
        - ``verbosity < 0`` (``-q``): ``logging.ERROR``
        - ``verbosity == 0`` (default): ``logging.WARNING``
        - ``verbosity == 1`` (``-v``): ``logging.INFO``
        - ``verbosity >= 2`` (``-vv``): ``logging.DEBUG``
    """
    if verbosity < 0:
        return logging.ERROR
    if verbosity == 0:
        return logging.WARNING
    if verbosity == 1:
        return logging.INFO
    return logging.DEBUG


def configure_logging(
    verbosity: int = 0,
    *,
    logger: logging.Logger | None = None,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure a logger according to ``-q`` / default / ``-v`` / ``-vv``.

    If ``logger`` is omitted, configures the ``qm_wannier.io`` module logger.
    Existing stream handlers owned by this helper are updated in-place rather
    than duplicated across repeated calls.
    """
    target = logger if logger is not None else logging.getLogger(_DEFAULT_LOGGER_NAME)
    level = resolve_log_level(verbosity)
    target.setLevel(level)

    fmt = logging.Formatter("%(levelname)s [%(name)s] %(message)s")
    managed_handler: logging.StreamHandler | None = None
    for handler in target.handlers:
        if getattr(handler, "_qm_wannier_managed", False):
            managed_handler = handler  # type: ignore[assignment]
            break

    if managed_handler is None:
        if not target.handlers:
            managed_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
            managed_handler._qm_wannier_managed = True  # type: ignore[attr-defined]
            managed_handler.setFormatter(fmt)
            target.addHandler(managed_handler)
    else:
        if stream is not None:
            managed_handler.setStream(stream)
        managed_handler.setFormatter(fmt)

    for handler in target.handlers:
        if getattr(handler, "_qm_wannier_managed", False):
            handler.setLevel(level)

    return target


def add_verbosity_args(
    parser: argparse.ArgumentParser,
    *,
    suppress_default: bool = False,
) -> None:
    """Add standard mutually exclusive ``-q`` / ``-v`` / ``-vv`` flags.

    Pass ``suppress_default=True`` on subparsers so flags given before the
    subcommand are not overwritten by subparser defaults.
    """
    group = parser.add_mutually_exclusive_group()
    quiet_kwargs: dict[str, object] = {
        "action": "store_true",
        "help": "Suppress warnings and informational output (ERROR level only).",
    }
    verbose_kwargs: dict[str, object] = {
        "action": "count",
        "default": argparse.SUPPRESS if suppress_default else 0,
        "help": "Increase diagnostic verbosity (-v for INFO, -vv for DEBUG).",
    }
    if suppress_default:
        quiet_kwargs["default"] = argparse.SUPPRESS
    group.add_argument("-q", "--quiet", **quiet_kwargs)  # type: ignore[arg-type]
    group.add_argument("-v", "--verbose", **verbose_kwargs)  # type: ignore[arg-type]


def verbosity_from_args(args: argparse.Namespace) -> int:
    """Extract the signed verbosity integer from parsed CLI arguments."""
    if getattr(args, "quiet", False):
        return -1
    return int(getattr(args, "verbose", 0))


def _parse_float(token: str) -> float:
    """Parse a float token, normalizing Fortran ``D``/``d`` exponent notation."""
    return float(token.replace("D", "E").replace("d", "e"))


def _parse_bool(token: str) -> bool:
    """Parse Wannier90/VASP boolean tokens (``T``, ``F``, ``.true.``, ``false``, ...)."""
    norm = token.strip().strip(".").lower()
    if norm in ("t", "true"):
        return True
    if norm in ("f", "false"):
        return False
    raise ValueError(f"Invalid boolean token: {token!r}")


SpinOrder = Literal["interleaved", "blocked"]


def _length_scale(unit: str) -> float:
    """Return multiplicative factor to convert ``unit`` to Angstroms (Å)."""
    normalized = unit.strip().lower()
    if normalized == "ang":
        return 1.0
    if normalized == "bohr":
        return BOHR_TO_ANG
    raise WoutParseError(f"Unsupported Wannier90 length unit: {unit!r}")


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class SpinMetadata:
    """Unified spin / spin-orbit metadata resolved across Wannier90 and VASP files.

    In VASP relativistic (SOC) calculations, spinors are represented in a
    **single spin channel** (``ISPIN = 1``, ``LNONCOLLINEAR = T``, ``LSORBIT = T``)
    with twice the number of bands and Wannier functions.

    Attributes:
        spinors: ``True`` if the Wannier basis consists of 2-component spinors.
        spin_order: Spinor basis ordering when ``spinors=True``:
            ``"interleaved"`` (``[1↑, 1↓, 2↑, 2↓, ...]``, VASP 6 ``LOCPROJ`` / W90)
            or ``"blocked"`` (``[1↑..N↑, 1↓..N↓]``); ``None`` when non-spinor.
        ispin: VASP ``ISPIN`` (``1`` or ``2``) if known.
        lnoncollinear: VASP ``LNONCOLLINEAR`` if known.
        lsorbit: VASP ``LSORBIT`` if known.
        saxis: Normalized Cartesian spin quantization axis, shape ``(3,)``
            (defaults to ``[0, 0, 1]`` when ``spinors=True`` and unspecified).
        source: Diagnostic tag showing where ``spinors`` was determined
            (``"explicit"``, ``"win"``, ``"outcar"``, ``"wout"``, or ``"default"``).
    """

    spinors: bool = False
    spin_order: SpinOrder | None = None
    ispin: int | None = None
    lnoncollinear: bool | None = None
    lsorbit: bool | None = None
    saxis: np.ndarray | None = None
    source: str = "default"


@dataclass
class AtomSite:
    """Single atomic site parsed from ``seedname.wout``.

    Attributes:
        symbol: Chemical element / site label (e.g., ``"Mo"``, ``"S"``).
        index: 1-based index within the species as reported by Wannier90.
        frac_coords: Fractional direct-lattice coordinates, shape ``(3,)``.
        cart_coords: Cartesian coordinates in **Å**, shape ``(3,)``.
    """

    symbol: str
    index: int
    frac_coords: np.ndarray
    cart_coords: np.ndarray


@dataclass
class WoutData:
    """Structured data parsed from a Wannier90 ``seedname.wout`` file.

    All dimensional fields are normalized to Angstrom-based units:

    - ``lattice_vectors``: shape ``(3, 3)``, rows are :math:`\\mathbf{a}_1, \\mathbf{a}_2, \\mathbf{a}_3` in **Å**.
    - ``reciprocal_vectors``: shape ``(3, 3)``, rows are :math:`\\mathbf{b}_1, \\mathbf{b}_2, \\mathbf{b}_3` in **Å^-1**
      using Wannier90's :math:`\\mathbf{a}_i \\cdot \\mathbf{b}_j = 2\\pi \\delta_{ij}` convention.
    - ``cell_volume``: unit-cell volume in **Å^3**.
    - ``atoms``: list of :class:`AtomSite` with ``cart_coords`` in **Å**.
    - ``initial_wannier_centres`` / ``wannier_centres``: shape ``(num_wann, 3)`` in **Å**.
    - ``initial_wannier_spreads`` / ``wannier_spreads``: shape ``(num_wann,)`` in **Å^2**.
    - ``omega_i``, ``omega_d``, ``omega_od``, ``omega_total``: spread components in **Å^2**.
    """

    source: Path | None = None
    length_unit: str = "Ang"
    source_length_unit: str = "Ang"
    num_wann: int | None = None
    num_bands: int | None = None
    mp_grid: tuple[int, int, int] | None = None
    num_kpts: int | None = None
    lattice_vectors: np.ndarray | None = None
    reciprocal_vectors: np.ndarray | None = None
    cell_volume: float | None = None
    atoms: list[AtomSite] = field(default_factory=list)
    initial_wannier_centres: np.ndarray | None = None
    initial_wannier_spreads: np.ndarray | None = None
    wannier_centres: np.ndarray | None = None
    wannier_spreads: np.ndarray | None = None
    omega_i: float | None = None
    omega_d: float | None = None
    omega_od: float | None = None
    omega_total: float | None = None
    fermi_energy: float | None = None
    spinors: bool | None = None
    spin_channel: str | None = None
    spinor_plot_mode: str | None = None
    converged_disentanglement: bool | None = None
    converged_wannierise: bool | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class WinData:
    """Structured data parsed from a Wannier90 ``seedname.win`` file.

    Attributes:
        source: Source ``.win`` file path if loaded from disk.
        fermi_energy: Fermi energy in **eV**, or ``None`` if not specified.
        spinors: Value of the Wannier90 ``spinors`` boolean keyword, or ``None``.
        num_wann: Number of Wannier functions declared in ``.win``, or ``None``.
        num_bands: Number of input Bloch bands declared in ``.win``, or ``None``.
        spin: Collinear ``spin`` channel (``"up"``/``"down"``) if specified.
        warnings: Diagnostic warnings collected during parsing.
    """

    source: Path | None = None
    fermi_energy: float | None = None
    spinors: bool | None = None
    num_wann: int | None = None
    num_bands: int | None = None
    spin: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class VaspData:
    """Structured data parsed from a VASP output file (e.g., ``OUTCAR``).

    Attributes:
        source: Source VASP file path if loaded from disk.
        fermi_energy: Last reported Fermi energy in **eV**, or ``None`` if absent.
        fermi_occurrences: Number of ``E-fermi`` lines encountered.
        ispin: VASP ``ISPIN`` (``1`` or ``2``), or ``None`` if absent.
        lnoncollinear: VASP ``LNONCOLLINEAR`` boolean, or ``None`` if absent.
        lsorbit: VASP ``LSORBIT`` boolean, or ``None`` if absent.
        saxis: Spin quantization axis ``SAXIS`` in Cartesian coordinates, shape ``(3,)``.
        warnings: Diagnostic warnings collected during parsing.
    """

    source: Path | None = None
    fermi_energy: float | None = None
    fermi_occurrences: int = 0
    ispin: int | None = None
    lnoncollinear: bool | None = None
    lsorbit: bool | None = None
    saxis: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def spinors(self) -> bool | None:
        """Infer 2-component spinor mode from VASP ``LNONCOLLINEAR`` / ``LSORBIT``."""
        if self.lnoncollinear is True or self.lsorbit is True:
            return True
        if self.lnoncollinear is False:
            return False
        return None


@dataclass
class HRData:
    """Real-space tight-binding Hamiltonian loaded from ``seedname_hr.dat``.

    Attributes:
        header: First comment/timestamp line of ``seedname_hr.dat``.
        num_wann: Number of Wannier functions :math:`N_W`.
        nrpts: Number of Wigner-Seitz lattice vectors :math:`N_R`.
        r_vectors: Integer lattice vectors :math:`\\mathbf{R} = (R_1, R_2, R_3)`,
            shape ``(nrpts, 3)``, dtype ``int64``.
        degeneracies: Wigner-Seitz degeneracies :math:`g(\\mathbf{R}) \\ge 1`,
            shape ``(nrpts,)``, dtype ``int64``.
        hoppings: Complex Hamiltonian matrices :math:`H_{mn}(\\mathbf{R})` in **eV**,
            shape ``(nrpts, num_wann, num_wann)``, dtype ``complex128``.
            **Important:** When ``degeneracy_applied`` is ``True`` (the default
            from :func:`read_hr_dat`), ``hoppings`` has already been divided by
            ``degeneracies[:, None, None]``, i.e. it stores
            :math:`H_{mn}(\\mathbf{R}) / g(\\mathbf{R})` ready for direct Fourier
            summation :math:`H_{mn}(\\mathbf{k}) = \\sum_{\\mathbf{R}} \\text{hoppings}[\\mathbf{R}, m, n] e^{i\\mathbf{k}\\cdot\\mathbf{R}}`.
        degeneracy_applied: Whether ``hoppings`` has been divided by
            ``degeneracies`` upon loading.
        source: Source file path if loaded from disk.
        unit: Energy unit string (always ``"eV"``).
    """

    header: str
    num_wann: int
    nrpts: int
    r_vectors: np.ndarray
    degeneracies: np.ndarray
    hoppings: np.ndarray
    degeneracy_applied: bool = True
    spinors: bool = False
    spin_order: SpinOrder | None = None
    source: Path | None = None
    unit: str = "eV"

    @property
    def num_orbitals(self) -> int:
        """Return number of spatial Wannier orbitals (``num_wann // 2`` for spinors)."""
        return self.num_wann // 2 if self.spinors else self.num_wann

    def spin_flip_norm(self) -> float:
        """Return :math:`\\max_{\\mathbf{R}} \\| H_{\\uparrow\\downarrow}(\\mathbf{R}) \\|_\\infty` in **eV**.

        Returns ``0.0`` for non-spinor Hamiltonians. Uses ``spin_order``
        (``"interleaved"`` or ``"blocked"``) to slice the off-diagonal spin blocks.
        """
        if not self.spinors:
            return 0.0
        if self.spin_order == "blocked":
            half = self.num_wann // 2
            up_dn = self.hoppings[:, :half, half:]
            dn_up = self.hoppings[:, half:, :half]
        else:
            up_dn = self.hoppings[:, 0::2, 1::2]
            dn_up = self.hoppings[:, 1::2, 0::2]
        return float(max(np.max(np.abs(up_dn)), np.max(np.abs(dn_up))))

    @property
    def raw_hoppings(self) -> np.ndarray:
        """Return un-divided :math:`H_{mn}(\\mathbf{R})` in **eV** (multiplies back by ``degeneracies`` if applied)."""
        if self.degeneracy_applied:
            return self.hoppings * self.degeneracies[:, np.newaxis, np.newaxis]
        return self.hoppings

    @property
    def weighted_hoppings(self) -> np.ndarray:
        """Return degeneracy-weighted :math:`H_{mn}(\\mathbf{R}) / g(\\mathbf{R})` in **eV**."""
        if self.degeneracy_applied:
            return self.hoppings
        return self.hoppings / self.degeneracies[:, np.newaxis, np.newaxis]

    @property
    def r_zero_index(self) -> int | None:
        """Return index of :math:`\\mathbf{R} = (0, 0, 0)`, or ``None`` if absent."""
        matches = np.flatnonzero(np.all(self.r_vectors == 0, axis=1))
        if matches.size == 0:
            return None
        return int(matches[0])

    def max_hermiticity_error(self) -> float:
        """Compute :math:`\\max_{\\mathbf{R}} \\| H(\\mathbf{R}) - H(-\\mathbf{R})^\\dagger \\|_\\infty` in **eV**.

        Returns ``float("inf")`` if any :math:`\\mathbf{R}` lacks a matching
        :math:`-\\mathbf{R}` partner in ``r_vectors``. Uses the stored
        ``hoppings`` array directly (which respects Hermiticity identically
        whether or not degeneracy weights are applied, provided
        :math:`g(\\mathbf{R}) = g(-\\mathbf{R})`).
        """
        r_index: dict[tuple[int, int, int], int] = {
            (int(r[0]), int(r[1]), int(r[2])): idx
            for idx, r in enumerate(self.r_vectors)
        }
        max_err = 0.0
        for idx, r in enumerate(self.r_vectors):
            neg_key = (-int(r[0]), -int(r[1]), -int(r[2]))
            neg_idx = r_index.get(neg_key)
            if neg_idx is None:
                return float("inf")
            diff = np.max(np.abs(self.hoppings[idx] - self.hoppings[neg_idx].conj().T))
            if diff > max_err:
                max_err = float(diff)
        return max_err


# ---------------------------------------------------------------------------
# WoutParser (Two-stage regex matching/parsing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RegexRule:
    """Two-stage regex rule: Stage-1 fast trigger + Stage-2 strict parser."""

    name: str
    match_re: re.Pattern[str]
    parse_re: re.Pattern[str]


class WoutParser:
    """Defensive Wannier90 ``seedname.wout`` parser using two-stage regexes.

    Architecture:
        - **Stage 1 (Trigger):** Fast, permissive regexes detect lines of
          interest (e.g., ``Lattice Vectors``, ``a_1``, ``WF centre and spread``).
        - **Stage 2 (Extract):** Strict named-group regexes parse values only on
          lines that passed Stage 1.

    If Stage 1 matches a line but Stage 2 fails, the parser never silently drops
    the line: in loose mode (``strict=False``, default) it logs a ``WARNING``
    with the line number and raw text and appends a message to
    ``WoutData.warnings``; in strict mode (``strict=True``) it raises
    :class:`WoutParseError`.

    All length-dependent outputs are normalized to Angstrom-based units
    (Å, Å^-1, Å^2, Å^3).
    """

    # Stage 1 (trigger) and Stage 2 (strict parse) rules.
    _RULE_LENGTH_UNIT = _RegexRule(
        name="length_unit",
        match_re=re.compile(r"\bLength Unit\b", re.IGNORECASE),
        parse_re=re.compile(
            r"\bLength Unit\s*:\s*(?P<unit>Ang|Bohr)\b", re.IGNORECASE
        ),
    )
    _RULE_NUM_WANN = _RegexRule(
        name="num_wann",
        match_re=re.compile(r"Number of Wannier Functions"),
        parse_re=re.compile(r"Number of Wannier Functions\s*:\s*(?P<value>\d+)"),
    )
    _RULE_NUM_BANDS = _RegexRule(
        name="num_bands",
        match_re=re.compile(r"Number of input Bloch states"),
        parse_re=re.compile(r"Number of input Bloch states\s*:\s*(?P<value>\d+)"),
    )
    _RULE_MP_GRID = _RegexRule(
        name="mp_grid",
        match_re=re.compile(r"\bGrid size\s*="),
        parse_re=re.compile(
            r"\bGrid size\s*=\s*(?P<nk1>\d+)\s*x\s*(?P<nk2>\d+)\s*x\s*(?P<nk3>\d+)"
        ),
    )
    _RULE_NUM_KPTS = _RegexRule(
        name="num_kpts",
        match_re=re.compile(r"\b(?:Total points|Number of k-points)\s*="),
        parse_re=re.compile(
            r"\b(?:Total points|Number of k-points)\s*=\s*(?P<value>\d+)"
        ),
    )
    _RULE_LATTICE_HEADER = _RegexRule(
        name="lattice_header",
        match_re=re.compile(r"\bLattice Vectors\b"),
        parse_re=re.compile(r"\bLattice Vectors\s*\((?P<unit>Ang|Bohr)\)", re.IGNORECASE),
    )
    _RULE_LATTICE_VEC = _RegexRule(
        name="lattice_vector",
        match_re=re.compile(r"^\s*a_[123]\b"),
        parse_re=re.compile(
            rf"^\s*a_(?P<idx>[123])\s+(?P<x>{_FLOAT_RE})\s+(?P<y>{_FLOAT_RE})\s+(?P<z>{_FLOAT_RE})\s*$"
        ),
    )
    _RULE_CELL_VOLUME = _RegexRule(
        name="cell_volume",
        match_re=re.compile(r"\bUnit Cell Volume\b"),
        parse_re=re.compile(
            rf"\bUnit Cell Volume\s*:\s*(?P<vol>{_FLOAT_RE})(?:\s*\((?P<unit>Ang|Bohr)\^3\))?",
            re.IGNORECASE,
        ),
    )
    _RULE_RECIP_HEADER = _RegexRule(
        name="reciprocal_header",
        match_re=re.compile(r"\bReciprocal-Space Vectors\b"),
        parse_re=re.compile(
            r"\bReciprocal-Space Vectors\s*\((?P<unit>Ang|Bohr)\^-1\)", re.IGNORECASE
        ),
    )
    _RULE_RECIP_VEC = _RegexRule(
        name="reciprocal_vector",
        match_re=re.compile(r"^\s*b_[123]\b"),
        parse_re=re.compile(
            rf"^\s*b_(?P<idx>[123])\s+(?P<x>{_FLOAT_RE})\s+(?P<y>{_FLOAT_RE})\s+(?P<z>{_FLOAT_RE})\s*$"
        ),
    )
    _RULE_ATOM_HEADER = _RegexRule(
        name="atom_table_header",
        match_re=re.compile(r"\|\s*Site\s+Fractional Coordinate"),
        parse_re=re.compile(
            r"\|\s*Site\s+Fractional Coordinate\s+Cartesian Coordinate\s*\((?P<unit>Ang|Bohr)\)",
            re.IGNORECASE,
        ),
    )
    _RULE_ATOM_ROW = _RegexRule(
        name="atom_site",
        match_re=re.compile(r"^\s*\|(?!\s*[-+])"),
        parse_re=re.compile(
            rf"^\s*\|\s*(?P<symbol>[A-Za-z][A-Za-z0-9_]*)\s+(?P<index>\d+)\s+"
            rf"(?P<fx>{_FLOAT_RE})\s+(?P<fy>{_FLOAT_RE})\s+(?P<fz>{_FLOAT_RE})\s*\|\s*"
            rf"(?P<cx>{_FLOAT_RE})\s+(?P<cy>{_FLOAT_RE})\s+(?P<cz>{_FLOAT_RE})\s*\|\s*$"
        ),
    )
    _RULE_WF_CENTRE = _RegexRule(
        name="wf_centre_and_spread",
        match_re=re.compile(r"WF centre and spread"),
        parse_re=re.compile(
            rf"WF centre and spread\s+(?P<idx>\d+)\s*\(\s*"
            rf"(?P<x>{_FLOAT_RE})\s*,\s*(?P<y>{_FLOAT_RE})\s*,\s*(?P<z>{_FLOAT_RE})\s*\)\s+"
            rf"(?P<spread>{_FLOAT_RE})"
        ),
    )
    _RULE_SPREAD_COMPONENT = _RegexRule(
        name="spread_component",
        match_re=re.compile(r"\bOmega[\s_]+(?:I|D|OD|Total)\s*="),
        parse_re=re.compile(
            rf"(?:(?:Spreads|Final\s+Spread|Total\s+Spread)\s*\((?P<unit>Ang|Bohr)\^2\)\s+)?"
            rf"\bOmega[\s_]+(?P<kind>I|D|OD|Total)\s*=\s*(?P<value>{_FLOAT_RE})",
            re.IGNORECASE,
        ),
    )
    _RULE_FERMI_ENERGY = _RegexRule(
        name="fermi_energy",
        match_re=re.compile(
            r"\bFermi\s+energy\b(?!\s*(?:min|max|step|_))(?:\s*\(eV\))?\s*[:=]",
            re.IGNORECASE,
        ),
        parse_re=re.compile(
            rf"\bFermi\s+energy(?:\s*\(eV\))?\s*[:=]\s*(?P<value>{_FLOAT_RE})",
            re.IGNORECASE,
        ),
    )
    _RULE_SPINOR_FLAG = _RegexRule(
        name="wout_spinors",
        match_re=re.compile(
            r"\b(?:Using spinor wavefunctions|Spinors)\s*:", re.IGNORECASE
        ),
        parse_re=re.compile(
            r"\b(?:Using spinor wavefunctions|Spinors)\s*:\s*(?P<value>\.?true\.?|\.?false\.?|[tf])\b",
            re.IGNORECASE,
        ),
    )
    _RULE_SPINOR_PLOT_MODE = _RegexRule(
        name="spinor_plot_mode",
        match_re=re.compile(r"Plotting mode for spinor WFs", re.IGNORECASE),
        parse_re=re.compile(
            r"Plotting mode for spinor WFs\s*:\s*(?P<mode>\S+)", re.IGNORECASE
        ),
    )
    _RULE_SPIN_CHANNEL = _RegexRule(
        name="spin_channel",
        match_re=re.compile(r"Wavefunction spin channel", re.IGNORECASE),
        parse_re=re.compile(
            r"Wavefunction spin channel\s*:\s*(?P<channel>up|down)\b", re.IGNORECASE
        ),
    )

    _RE_IGNORING_SPINORS = re.compile(r"Ignoring\s*<\s*spinors\s*>", re.IGNORECASE)
    _RE_SPINOR_PHASE_LINE = re.compile(r"Include phase for spinor WFs", re.IGNORECASE)
    _RE_TABLE_BORDER = re.compile(r"^\s*[*+][-=+]+[*+]\s*$")
    _RE_INITIAL_STATE = re.compile(r"^\s*Initial State\s*$")
    _RE_FINAL_STATE = re.compile(r"^\s*Final State\s*$")
    _RE_SUM_CENTRES = re.compile(r"Sum of centres and spreads")
    _RE_DIS_CONV = re.compile(
        r"(?:Disentanglement convergence criteria satisfied|Disentanglement converged)",
        re.IGNORECASE,
    )
    _RE_DIS_MAXITER = re.compile(
        r"Maximum number of disentanglement iterations reached", re.IGNORECASE
    )
    _RE_WAN_CONV = re.compile(
        r"(?:Wannierisation convergence criteria satisfied|Wannierisation converged)",
        re.IGNORECASE,
    )
    _RE_WAN_MAXITER = re.compile(
        r"Maximum number of wannierisation iterations reached", re.IGNORECASE
    )

    def __init__(
        self,
        *,
        verbosity: int = 0,
        strict: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.verbosity = verbosity
        self.strict = strict
        self.logger = configure_logging(verbosity, logger=logger)

    def _match_and_parse(
        self,
        rule: _RegexRule,
        line: str,
        lineno: int,
        warnings_list: list[str],
    ) -> re.Match[str] | None:
        """Apply Stage-1 trigger and Stage-2 strict parse to ``line``."""
        if not rule.match_re.search(line):
            return None

        self.logger.debug(
            "Line %d triggered Stage-1 rule '%s': %s",
            lineno,
            rule.name,
            line.rstrip(),
        )
        match = rule.parse_re.search(line)
        if match is None:
            msg = (
                f"Line {lineno}: matched Stage-1 trigger '{rule.name}' "
                f"but failed Stage-2 parse: {line.strip()!r}"
            )
            warnings_list.append(msg)
            self.logger.warning("%s", msg)
            if self.strict:
                raise WoutParseError(msg)
            return None

        self.logger.debug(
            "Line %d parsed Stage-2 rule '%s' -> %s",
            lineno,
            rule.name,
            match.groupdict(),
        )
        return match

    def _warn(self, message: str, warnings_list: list[str]) -> None:
        """Emit a diagnostic warning (and raise in strict mode)."""
        warnings_list.append(message)
        self.logger.warning("%s", message)
        if self.strict:
            raise WoutParseError(message)

    def _parse_single_file(self, file_path: Path) -> WoutData:
        """Parse a single Wannier90 ``seedname.wout`` file from disk."""
        self.logger.info("Parsing Wannier90 .wout file: %s", file_path)
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            return self.parse_lines(fh, source=file_path)

    def parse_file(self, path: str | Path | None = None) -> WoutData:
        """Parse a Wannier90 ``seedname.wout`` file, or smart-search a directory.

        If ``path`` is ``None``, defaults to smart-searching ``"./"`` via
        :meth:`parse_directory`. If ``path`` points to a directory, smart-searches
        that directory. Otherwise parses the specified ``.wout`` file directly.
        """
        if path is None:
            return self.parse_directory(Path("."))
        target = Path(path)
        if target.is_dir():
            return self.parse_directory(target)
        return self._parse_single_file(target)

    def parse_directory(
        self,
        directory: str | Path = ".",
        *,
        coord_tol: float = 1e-4,
        vol_tol: float = 1e-3,
        centre_tol: float = 1e-4,
        spread_tol: float = 1e-5,
    ) -> WoutData:
        """Smart-search ``directory`` (default ``"./"``) for ``*.wout`` files.

        Behavior:
            - **0 files:** raises :class:`FileNotFoundError`.
            - **1 file:** parses and returns it directly.
            - **>1 files:** logs a ``WARNING``, parses **all** candidates, and
              compares physical parameters against the newest file (by
              modification time ``st_mtime_ns``):

              1. If any critical physical parameter differs (``num_wann``,
                 ``lattice_vectors``, ``reciprocal_vectors``, ``cell_volume``,
                 atomic species/positions, ``mp_grid``, ``num_kpts``), raises
                 :class:`WoutConflictError` because the files represent
                 different physical systems.
              2. If only non-critical parameters differ (e.g., spreads,
                 Wannier centres, convergence status, ``num_bands``,
                 ``source_length_unit``), logs a ``WARNING`` detailing the
                 differences and returns the **newer** file.
        """
        dir_path = Path(directory)
        candidates = find_wout_files(dir_path)

        if not candidates:
            raise FileNotFoundError(
                f"No .wout files found in directory: {dir_path}"
            )

        if len(candidates) == 1:
            self.logger.info(
                "Smart search found single .wout file in %s: %s",
                dir_path,
                candidates[0].name,
            )
            return self._parse_single_file(candidates[0])

        names = ", ".join(p.name for p in candidates)
        multi_msg = (
            f"Found {len(candidates)} .wout files in {dir_path} "
            f"(newest first: {names}); parsing all to check physical consistency."
        )
        self.logger.warning("%s", multi_msg)

        parsed = [self._parse_single_file(p) for p in candidates]
        selected = parsed[0]
        selected_name = selected.source.name if selected.source else "<unknown>"

        # 1. Check critical physical parameters (must match across all .wout files).
        critical_conflicts: list[str] = []
        for other in parsed[1:]:
            diffs = _compare_wout_critical(
                selected,
                other,
                coord_tol=coord_tol,
                vol_tol=vol_tol,
            )
            if diffs:
                other_name = other.source.name if other.source else "<unknown>"
                critical_conflicts.append(
                    f"{selected_name} vs {other_name}: " + "; ".join(diffs)
                )

        if critical_conflicts:
            raise WoutConflictError(
                f"Conflicting physical systems among .wout files in {dir_path}: "
                + " | ".join(critical_conflicts)
            )

        # 2. Check non-critical parameters (warn and keep the newer file).
        selected.warnings.append(multi_msg)
        noncritical_diffs: list[str] = []
        for other in parsed[1:]:
            diffs = _compare_wout_noncritical(
                selected,
                other,
                centre_tol=centre_tol,
                spread_tol=spread_tol,
            )
            if diffs:
                other_name = other.source.name if other.source else "<unknown>"
                noncritical_diffs.append(
                    f"{selected_name} vs {other_name}: " + "; ".join(diffs)
                )

        if noncritical_diffs:
            diff_msg = (
                f"Non-critical parameters differ across .wout files in {dir_path} "
                f"({' | '.join(noncritical_diffs)}); selecting newer file '{selected_name}'."
            )
            self.logger.warning("%s", diff_msg)
            selected.warnings.append(diff_msg)
        else:
            self.logger.info(
                "All %d .wout files in %s agree; selecting newer file '%s'.",
                len(parsed),
                dir_path,
                selected_name,
            )

        return selected

    def parse_lines(
        self,
        lines: Iterable[str],
        *,
        source: Path | None = None,
    ) -> WoutData:
        """Parse Wannier90 ``.wout`` content from any line iterable."""
        data = WoutData(source=source, length_unit="Ang", source_length_unit="Ang")
        warnings_list = data.warnings

        # Track section-local units (defaulting to main declared unit, which defaults to Ang).
        main_unit = "Ang"
        lattice_unit: str | None = None
        recip_unit: str | None = None
        atom_unit: str | None = None
        spread_unit: str | None = None

        lattice_rows: dict[int, np.ndarray] = {}
        recip_rows: dict[int, np.ndarray] = {}
        raw_volume: tuple[float, str | None] | None = None
        raw_atoms: list[tuple[str, int, np.ndarray, np.ndarray]] = []
        initial_wfs: dict[int, tuple[np.ndarray, float]] = {}
        final_wfs: dict[int, tuple[np.ndarray, float]] = {}
        raw_omegas: dict[str, tuple[float, str | None]] = {}

        in_atoms_table = False
        wf_section: str | None = None  # "initial" | "final" | None

        for lineno, line in enumerate(lines, start=1):
            # --- Atomic positions table state machine ---
            if in_atoms_table:
                if self._RE_TABLE_BORDER.match(line):
                    if line.lstrip().startswith("*"):
                        in_atoms_table = False
                        self.logger.debug("Line %d closed atomic sites table.", lineno)
                    continue
                if not line.strip():
                    in_atoms_table = False
                    continue
                m_atom = self._match_and_parse(
                    self._RULE_ATOM_ROW, line, lineno, warnings_list
                )
                if m_atom is not None:
                    frac = np.array(
                        [
                            _parse_float(m_atom.group("fx")),
                            _parse_float(m_atom.group("fy")),
                            _parse_float(m_atom.group("fz")),
                        ],
                        dtype=np.float64,
                    )
                    cart = np.array(
                        [
                            _parse_float(m_atom.group("cx")),
                            _parse_float(m_atom.group("cy")),
                            _parse_float(m_atom.group("cz")),
                        ],
                        dtype=np.float64,
                    )
                    raw_atoms.append(
                        (m_atom.group("symbol"), int(m_atom.group("index")), frac, cart)
                    )
                continue

            # --- Section transitions for WF states ---
            if self._RE_INITIAL_STATE.match(line):
                wf_section = "initial"
                initial_wfs.clear()
                self.logger.debug("Line %d entered Initial State block.", lineno)
                continue
            if self._RE_FINAL_STATE.match(line):
                wf_section = "final"
                final_wfs.clear()
                self.logger.debug("Line %d entered Final State block.", lineno)
                continue
            if self._RE_SUM_CENTRES.search(line):
                if wf_section is not None:
                    self.logger.debug(
                        "Line %d closed %s State block.", lineno, wf_section
                    )
                wf_section = None
                continue

            # --- Table header for atomic sites ---
            m_atom_hdr = self._match_and_parse(
                self._RULE_ATOM_HEADER, line, lineno, warnings_list
            )
            if m_atom_hdr is not None:
                in_atoms_table = True
                atom_unit = m_atom_hdr.group("unit")
                raw_atoms.clear()
                self.logger.debug(
                    "Line %d entered atomic sites table (unit=%s).", lineno, atom_unit
                )
                continue

            # --- Main parameters & k-grid (note: mp_grid and num_kpts may share a line) ---
            m_unit = self._match_and_parse(
                self._RULE_LENGTH_UNIT, line, lineno, warnings_list
            )
            if m_unit is not None:
                main_unit = m_unit.group("unit")
                data.source_length_unit = main_unit
                continue

            m_nw = self._match_and_parse(
                self._RULE_NUM_WANN, line, lineno, warnings_list
            )
            if m_nw is not None:
                data.num_wann = int(m_nw.group("value"))
                continue

            m_nb = self._match_and_parse(
                self._RULE_NUM_BANDS, line, lineno, warnings_list
            )
            if m_nb is not None:
                data.num_bands = int(m_nb.group("value"))
                continue

            matched_kgrid = False
            m_mp = self._match_and_parse(
                self._RULE_MP_GRID, line, lineno, warnings_list
            )
            if m_mp is not None:
                data.mp_grid = (
                    int(m_mp.group("nk1")),
                    int(m_mp.group("nk2")),
                    int(m_mp.group("nk3")),
                )
                matched_kgrid = True

            m_nk = self._match_and_parse(
                self._RULE_NUM_KPTS, line, lineno, warnings_list
            )
            if m_nk is not None:
                data.num_kpts = int(m_nk.group("value"))
                matched_kgrid = True

            if matched_kgrid:
                continue

            # --- Lattice & reciprocal vectors ---
            m_lat_hdr = self._match_and_parse(
                self._RULE_LATTICE_HEADER, line, lineno, warnings_list
            )
            if m_lat_hdr is not None:
                lattice_unit = m_lat_hdr.group("unit")
                continue

            m_lat = self._match_and_parse(
                self._RULE_LATTICE_VEC, line, lineno, warnings_list
            )
            if m_lat is not None:
                idx = int(m_lat.group("idx"))
                lattice_rows[idx] = np.array(
                    [
                        _parse_float(m_lat.group("x")),
                        _parse_float(m_lat.group("y")),
                        _parse_float(m_lat.group("z")),
                    ],
                    dtype=np.float64,
                )
                continue

            m_vol = self._match_and_parse(
                self._RULE_CELL_VOLUME, line, lineno, warnings_list
            )
            if m_vol is not None:
                raw_volume = (_parse_float(m_vol.group("vol")), m_vol.group("unit"))
                continue

            m_rec_hdr = self._match_and_parse(
                self._RULE_RECIP_HEADER, line, lineno, warnings_list
            )
            if m_rec_hdr is not None:
                recip_unit = m_rec_hdr.group("unit")
                continue

            m_rec = self._match_and_parse(
                self._RULE_RECIP_VEC, line, lineno, warnings_list
            )
            if m_rec is not None:
                idx = int(m_rec.group("idx"))
                recip_rows[idx] = np.array(
                    [
                        _parse_float(m_rec.group("x")),
                        _parse_float(m_rec.group("y")),
                        _parse_float(m_rec.group("z")),
                    ],
                    dtype=np.float64,
                )
                continue

            # --- Wannier centres and spreads ---
            m_wf = self._match_and_parse(
                self._RULE_WF_CENTRE, line, lineno, warnings_list
            )
            if m_wf is not None:
                idx = int(m_wf.group("idx"))
                centre = np.array(
                    [
                        _parse_float(m_wf.group("x")),
                        _parse_float(m_wf.group("y")),
                        _parse_float(m_wf.group("z")),
                    ],
                    dtype=np.float64,
                )
                spread = _parse_float(m_wf.group("spread"))
                if wf_section == "initial":
                    initial_wfs[idx] = (centre, spread)
                elif wf_section == "final":
                    final_wfs[idx] = (centre, spread)
                else:
                    self.logger.debug(
                        "Line %d ignored intermediate WF centre/spread outside Initial/Final State.",
                        lineno,
                    )
                continue

            m_omega = self._match_and_parse(
                self._RULE_SPREAD_COMPONENT, line, lineno, warnings_list
            )
            if m_omega is not None:
                kind = m_omega.group("kind").lower()
                unit_token = m_omega.group("unit")
                if unit_token is not None:
                    spread_unit = unit_token
                raw_omegas[kind] = (_parse_float(m_omega.group("value")), unit_token)
                continue

            m_ef = self._match_and_parse(
                self._RULE_FERMI_ENERGY, line, lineno, warnings_list
            )
            if m_ef is not None:
                data.fermi_energy = _parse_float(m_ef.group("value"))
                continue

            m_sp = self._match_and_parse(
                self._RULE_SPINOR_FLAG, line, lineno, warnings_list
            )
            if m_sp is not None:
                data.spinors = _parse_bool(m_sp.group("value"))
                continue

            m_sp_plot = self._match_and_parse(
                self._RULE_SPINOR_PLOT_MODE, line, lineno, warnings_list
            )
            if m_sp_plot is not None:
                data.spinor_plot_mode = m_sp_plot.group("mode").lower()
                data.spinors = True
                continue

            m_sp_ch = self._match_and_parse(
                self._RULE_SPIN_CHANNEL, line, lineno, warnings_list
            )
            if m_sp_ch is not None:
                data.spin_channel = m_sp_ch.group("channel").lower()
                continue

            if self._RE_IGNORING_SPINORS.search(line) or self._RE_SPINOR_PHASE_LINE.search(line):
                if data.spinors is None:
                    data.spinors = True
                self.logger.debug("Line %d detected spinor marker: %s", lineno, line.strip())
                continue

            # --- Convergence markers ---
            if self._RE_DIS_CONV.search(line):
                data.converged_disentanglement = True
                self.logger.debug("Line %d detected disentanglement convergence.", lineno)
            elif self._RE_DIS_MAXITER.search(line):
                data.converged_disentanglement = False
                self.logger.debug(
                    "Line %d detected disentanglement max-iteration warning.", lineno
                )
            elif self._RE_WAN_CONV.search(line):
                data.converged_wannierise = True
                self.logger.debug("Line %d detected wannierisation convergence.", lineno)
            elif self._RE_WAN_MAXITER.search(line):
                data.converged_wannierise = False
                self.logger.debug(
                    "Line %d detected wannierisation max-iteration warning.", lineno
                )

        # -------------------------------------------------------------------
        # Post-processing & canonical unit normalization (-> Å, Å^-1, Å^2, Å^3)
        # -------------------------------------------------------------------
        if data.source_length_unit == "Ang":
            for candidate_unit in (lattice_unit, recip_unit, atom_unit, spread_unit):
                if candidate_unit is not None and candidate_unit.lower() != "ang":
                    data.source_length_unit = candidate_unit
                    main_unit = candidate_unit
                    break

        main_scale = _length_scale(main_unit)
        if main_scale != 1.0:
            self.logger.info(
                "Converting .wout length quantities from %s to Ang (scale=%.12f).",
                main_unit,
                main_scale,
            )

        if lattice_rows:
            if set(lattice_rows.keys()) == {1, 2, 3}:
                lat_scale = _length_scale(lattice_unit or main_unit)
                data.lattice_vectors = (
                    np.vstack([lattice_rows[1], lattice_rows[2], lattice_rows[3]])
                    * lat_scale
                )
            else:
                self._warn(
                    f"Incomplete lattice vectors parsed: found indices {sorted(lattice_rows)}",
                    warnings_list,
                )

        if recip_rows:
            if set(recip_rows.keys()) == {1, 2, 3}:
                rec_scale = _length_scale(recip_unit or main_unit)
                data.reciprocal_vectors = (
                    np.vstack([recip_rows[1], recip_rows[2], recip_rows[3]]) / rec_scale
                )
            else:
                self._warn(
                    f"Incomplete reciprocal-space vectors parsed: found indices {sorted(recip_rows)}",
                    warnings_list,
                )

        if raw_volume is not None:
            vol_val, vol_unit = raw_volume
            vol_scale = _length_scale(vol_unit or main_unit)
            data.cell_volume = vol_val * (vol_scale**3)

        if raw_atoms:
            at_scale = _length_scale(atom_unit or main_unit)
            data.atoms = [
                AtomSite(
                    symbol=sym,
                    index=idx,
                    frac_coords=frac,
                    cart_coords=cart * at_scale,
                )
                for sym, idx, frac, cart in raw_atoms
            ]
            for site_num, atom in enumerate(data.atoms, start=1):
                self.logger.info(
                    "Atom %2d: %-3s %2d | frac=(%9.5f, %9.5f, %9.5f) | cart=(%9.5f, %9.5f, %9.5f) Ang",
                    site_num,
                    atom.symbol,
                    atom.index,
                    atom.frac_coords[0],
                    atom.frac_coords[1],
                    atom.frac_coords[2],
                    atom.cart_coords[0],
                    atom.cart_coords[1],
                    atom.cart_coords[2],
                )

        wf_scale = _length_scale(spread_unit or main_unit)

        if initial_wfs:
            ordered = [initial_wfs[k] for k in sorted(initial_wfs)]
            data.initial_wannier_centres = (
                np.vstack([c for c, _ in ordered]) * wf_scale
            )
            data.initial_wannier_spreads = (
                np.array([s for _, s in ordered], dtype=np.float64) * (wf_scale**2)
            )

        if final_wfs:
            ordered = [final_wfs[k] for k in sorted(final_wfs)]
            data.wannier_centres = np.vstack([c for c, _ in ordered]) * wf_scale
            data.wannier_spreads = (
                np.array([s for _, s in ordered], dtype=np.float64) * (wf_scale**2)
            )
        elif initial_wfs:
            self._warn(
                "Final State block not found; falling back to Initial State Wannier centres/spreads.",
                warnings_list,
            )
            data.wannier_centres = data.initial_wannier_centres.copy()  # type: ignore[union-attr]
            data.wannier_spreads = data.initial_wannier_spreads.copy()  # type: ignore[union-attr]

        if data.num_wann is not None and data.wannier_centres is not None:
            if data.wannier_centres.shape[0] != data.num_wann:
                self._warn(
                    f"num_wann ({data.num_wann}) does not match parsed Wannier centre count "
                    f"({data.wannier_centres.shape[0]}).",
                    warnings_list,
                )

        for kind, (val, unit_token) in raw_omegas.items():
            s_scale = _length_scale(unit_token or spread_unit or main_unit)
            converted = val * (s_scale**2)
            if kind == "i":
                data.omega_i = converted
            elif kind == "d":
                data.omega_d = converted
            elif kind == "od":
                data.omega_od = converted
            elif kind == "total":
                data.omega_total = converted

        self.logger.info(
            "Parsed .wout summary: num_wann=%s, num_bands=%s, spinors=%s, atoms=%d, "
            "source_unit=%s -> %s, omega_total=%s Ang^2, warnings=%d",
            data.num_wann,
            data.num_bands,
            data.spinors,
            len(data.atoms),
            data.source_length_unit,
            data.length_unit,
            f"{data.omega_total:.6f}" if data.omega_total is not None else "None",
            len(data.warnings),
        )
        return data


# ---------------------------------------------------------------------------
# Smart .wout discovery and physical-consistency comparison helpers
# ---------------------------------------------------------------------------


def find_wout_files(directory: str | Path = ".") -> list[Path]:
    """Return all ``*.wout`` files in ``directory``, ordered newest-first.

    Files are sorted descending by modification time ``(st_mtime_ns, name)``
    so index ``0`` is always the newest file.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")
    files = [p for p in dir_path.glob("*.wout") if p.is_file()]
    files.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    return files


def read_wout(
    path: str | Path | None = None,
    *,
    verbosity: int = 0,
    strict: bool = False,
    logger: logging.Logger | None = None,
) -> WoutData:
    """Parse a Wannier90 ``.wout`` file, or smart-search ``"./"`` if ``path`` is ``None``."""
    return WoutParser(
        verbosity=verbosity,
        strict=strict,
        logger=logger,
    ).parse_file(path)


def _compare_optional_array(
    label: str,
    a: np.ndarray | None,
    b: np.ndarray | None,
    *,
    atol: float,
    unit: str = "",
) -> str | None:
    """Compare two optional NumPy arrays and return a diff description or ``None``."""
    if a is None and b is None:
        return None
    if a is None or b is None:
        return f"{label} ({'missing' if a is None else 'present'} vs {'missing' if b is None else 'present'})"
    if a.shape != b.shape:
        return f"{label} shape ({a.shape} vs {b.shape})"
    if not np.allclose(a, b, atol=atol, rtol=0.0):
        max_diff = float(np.max(np.abs(a - b)))
        suffix = f" {unit}" if unit else ""
        return f"{label} (max_diff={max_diff:.6g}{suffix})"
    return None


def _compare_optional_scalar(
    label: str,
    a: float | None,
    b: float | None,
    *,
    atol: float,
    rtol: float = 0.0,
    unit: str = "",
) -> str | None:
    """Compare two optional floats and return a diff description or ``None``."""
    if a is None and b is None:
        return None
    if a is None or b is None:
        return f"{label} ({a} vs {b})"
    if not np.isclose(a, b, atol=atol, rtol=rtol):
        suffix = f" {unit}" if unit else ""
        return f"{label} ({a:.6g} vs {b:.6g}{suffix})"
    return None


def _compare_wout_critical(
    ref: WoutData,
    other: WoutData,
    *,
    coord_tol: float = 1e-4,
    vol_tol: float = 1e-3,
) -> list[str]:
    """Compare critical physical parameters that define the crystal & HR manifold."""
    diffs: list[str] = []

    if ref.num_wann != other.num_wann:
        diffs.append(f"num_wann ({ref.num_wann} vs {other.num_wann})")

    if bool(ref.spinors) != bool(other.spinors):
        diffs.append(f"spinors ({ref.spinors} vs {other.spinors})")

    if ref.mp_grid != other.mp_grid:
        diffs.append(f"mp_grid ({ref.mp_grid} vs {other.mp_grid})")

    if ref.num_kpts != other.num_kpts:
        diffs.append(f"num_kpts ({ref.num_kpts} vs {other.num_kpts})")

    lat_diff = _compare_optional_array(
        "lattice_vectors",
        ref.lattice_vectors,
        other.lattice_vectors,
        atol=coord_tol,
        unit="Ang",
    )
    if lat_diff:
        diffs.append(lat_diff)

    rec_diff = _compare_optional_array(
        "reciprocal_vectors",
        ref.reciprocal_vectors,
        other.reciprocal_vectors,
        atol=coord_tol,
        unit="Ang^-1",
    )
    if rec_diff:
        diffs.append(rec_diff)

    vol_diff = _compare_optional_scalar(
        "cell_volume",
        ref.cell_volume,
        other.cell_volume,
        atol=vol_tol,
        rtol=1e-4,
        unit="Ang^3",
    )
    if vol_diff:
        diffs.append(vol_diff)

    if len(ref.atoms) != len(other.atoms):
        diffs.append(f"atom_count ({len(ref.atoms)} vs {len(other.atoms)})")
    else:
        for idx, (a, b) in enumerate(zip(ref.atoms, other.atoms), start=1):
            if a.symbol != b.symbol or a.index != b.index:
                diffs.append(
                    f"atom[{idx}] species ({a.symbol}{a.index} vs {b.symbol}{b.index})"
                )
                break
            if not np.allclose(a.frac_coords, b.frac_coords, atol=coord_tol, rtol=0.0):
                max_diff = float(np.max(np.abs(a.frac_coords - b.frac_coords)))
                diffs.append(
                    f"atom[{idx}] ({a.symbol}{a.index}) frac_coords (max_diff={max_diff:.6g})"
                )
                break
            if not np.allclose(a.cart_coords, b.cart_coords, atol=coord_tol, rtol=0.0):
                max_diff = float(np.max(np.abs(a.cart_coords - b.cart_coords)))
                diffs.append(
                    f"atom[{idx}] ({a.symbol}{a.index}) cart_coords (max_diff={max_diff:.6g} Ang)"
                )
                break

    return diffs


def _compare_wout_noncritical(
    ref: WoutData,
    other: WoutData,
    *,
    centre_tol: float = 1e-4,
    spread_tol: float = 1e-5,
) -> list[str]:
    """Compare non-critical Wannierisation/run parameters across ``.wout`` files."""
    diffs: list[str] = []

    if ref.num_bands != other.num_bands:
        diffs.append(f"num_bands ({ref.num_bands} vs {other.num_bands})")

    if ref.source_length_unit.lower() != other.source_length_unit.lower():
        diffs.append(
            f"source_length_unit ({ref.source_length_unit} vs {other.source_length_unit})"
        )

    for label, a, b, tol, unit in (
        ("wannier_centres", ref.wannier_centres, other.wannier_centres, centre_tol, "Ang"),
        ("wannier_spreads", ref.wannier_spreads, other.wannier_spreads, spread_tol, "Ang^2"),
        (
            "initial_wannier_centres",
            ref.initial_wannier_centres,
            other.initial_wannier_centres,
            centre_tol,
            "Ang",
        ),
        (
            "initial_wannier_spreads",
            ref.initial_wannier_spreads,
            other.initial_wannier_spreads,
            spread_tol,
            "Ang^2",
        ),
    ):
        arr_diff = _compare_optional_array(label, a, b, atol=tol, unit=unit)
        if arr_diff:
            diffs.append(arr_diff)

    for label, a, b in (
        ("omega_i", ref.omega_i, other.omega_i),
        ("omega_d", ref.omega_d, other.omega_d),
        ("omega_od", ref.omega_od, other.omega_od),
        ("omega_total", ref.omega_total, other.omega_total),
    ):
        sc_diff = _compare_optional_scalar(label, a, b, atol=spread_tol, unit="Ang^2")
        if sc_diff:
            diffs.append(sc_diff)

    ef_diff = _compare_optional_scalar(
        "fermi_energy", ref.fermi_energy, other.fermi_energy, atol=1e-4, unit="eV"
    )
    if ef_diff:
        diffs.append(ef_diff)

    if ref.converged_disentanglement != other.converged_disentanglement:
        diffs.append(
            f"converged_disentanglement ({ref.converged_disentanglement} vs {other.converged_disentanglement})"
        )
    if ref.converged_wannierise != other.converged_wannierise:
        diffs.append(
            f"converged_wannierise ({ref.converged_wannierise} vs {other.converged_wannierise})"
        )

    return diffs


# ---------------------------------------------------------------------------
# WinParser (Wannier90 seedname.win) and VaspParser (VASP OUTCAR)
# ---------------------------------------------------------------------------


class WinParser:
    """Defensive Wannier90 ``seedname.win`` parser using two-stage regexes.

    Extracts ``fermi_energy`` (in **eV**), ``spinors``, ``num_wann``,
    ``num_bands``, and collinear ``spin`` channel, stripping Wannier90 ``!``
    and ``#`` comments and skipping ``begin ... end`` blocks.
    """

    _RULE_FERMI_ENERGY = _RegexRule(
        name="win_fermi_energy",
        match_re=re.compile(r"\bfermi_energy\b(?!_)", re.IGNORECASE),
        parse_re=re.compile(
            rf"\bfermi_energy\b(?!_)\s*(?:=|:|\s)\s*(?P<value>{_FLOAT_RE})",
            re.IGNORECASE,
        ),
    )
    _RULE_SPINORS = _RegexRule(
        name="win_spinors",
        match_re=re.compile(r"\bspinors\b(?!_)", re.IGNORECASE),
        parse_re=re.compile(
            r"\bspinors\b(?!_)\s*(?:=|:|\s)\s*(?P<value>\.?true\.?|\.?false\.?|[tf])\b",
            re.IGNORECASE,
        ),
    )
    _RULE_NUM_WANN = _RegexRule(
        name="win_num_wann",
        match_re=re.compile(r"\bnum_wann\b", re.IGNORECASE),
        parse_re=re.compile(
            r"\bnum_wann\s*(?:=|:|\s)\s*(?P<value>\d+)\b", re.IGNORECASE
        ),
    )
    _RULE_NUM_BANDS = _RegexRule(
        name="win_num_bands",
        match_re=re.compile(r"\bnum_bands\b", re.IGNORECASE),
        parse_re=re.compile(
            r"\bnum_bands\s*(?:=|:|\s)\s*(?P<value>\d+)\b", re.IGNORECASE
        ),
    )
    _RULE_SPIN = _RegexRule(
        name="win_spin",
        match_re=re.compile(r"\bspin\b(?!_)", re.IGNORECASE),
        parse_re=re.compile(
            r"\bspin\b(?!_)\s*(?:=|:|\s)\s*(?P<value>up|down)\b", re.IGNORECASE
        ),
    )

    _RE_BLOCK_BEGIN = re.compile(r"^\s*begin\s+(?P<block>\S+)", re.IGNORECASE)
    _RE_BLOCK_END = re.compile(r"^\s*end\s+(?P<block>\S+)", re.IGNORECASE)

    def __init__(
        self,
        *,
        verbosity: int = 0,
        strict: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.verbosity = verbosity
        self.strict = strict
        self.logger = configure_logging(verbosity, logger=logger)

    @staticmethod
    def _strip_comments(line: str) -> str:
        """Strip Wannier90 inline comments starting at ``!`` or ``#``."""
        for marker in ("!", "#"):
            idx = line.find(marker)
            if idx != -1:
                line = line[:idx]
        return line

    def _match_and_parse(
        self,
        rule: _RegexRule,
        clean: str,
        raw_line: str,
        lineno: int,
        warnings_list: list[str],
    ) -> re.Match[str] | None:
        """Apply Stage-1 trigger and Stage-2 strict parse to a comment-stripped ``.win`` line."""
        if not rule.match_re.search(clean):
            return None

        self.logger.debug(
            "Line %d triggered Stage-1 rule '%s': %s",
            lineno,
            rule.name,
            clean.strip(),
        )
        match = rule.parse_re.search(clean)
        if match is None:
            msg = (
                f"Line {lineno}: matched Stage-1 trigger '{rule.name}' "
                f"but failed Stage-2 parse: {raw_line.strip()!r}"
            )
            warnings_list.append(msg)
            self.logger.warning("%s", msg)
            if self.strict:
                raise WinParseError(msg)
            return None

        self.logger.debug(
            "Line %d parsed Stage-2 rule '%s' -> %s",
            lineno,
            rule.name,
            match.groupdict(),
        )
        return match

    def parse_file(self, path: str | Path) -> WinData:
        """Parse a Wannier90 ``seedname.win`` file from disk."""
        file_path = Path(path)
        self.logger.info("Parsing Wannier90 .win file: %s", file_path)
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            return self.parse_lines(fh, source=file_path)

    def parse_lines(
        self,
        lines: Iterable[str],
        *,
        source: Path | None = None,
    ) -> WinData:
        """Parse Wannier90 ``.win`` content from any line iterable."""
        data = WinData(source=source)
        fermi_occurrences = 0
        in_block: str | None = None

        for lineno, raw_line in enumerate(lines, start=1):
            clean = self._strip_comments(raw_line)
            if not clean.strip():
                continue

            if in_block is not None:
                m_end = self._RE_BLOCK_END.match(clean)
                if m_end is not None and m_end.group("block").lower() == in_block:
                    in_block = None
                continue

            m_beg = self._RE_BLOCK_BEGIN.match(clean)
            if m_beg is not None:
                in_block = m_beg.group("block").lower()
                continue

            m_ef = self._match_and_parse(
                self._RULE_FERMI_ENERGY, clean, raw_line, lineno, data.warnings
            )
            if m_ef is not None:
                data.fermi_energy = _parse_float(m_ef.group("value"))
                fermi_occurrences += 1
                continue

            m_sp = self._match_and_parse(
                self._RULE_SPINORS, clean, raw_line, lineno, data.warnings
            )
            if m_sp is not None:
                data.spinors = _parse_bool(m_sp.group("value"))
                continue

            m_nw = self._match_and_parse(
                self._RULE_NUM_WANN, clean, raw_line, lineno, data.warnings
            )
            if m_nw is not None:
                data.num_wann = int(m_nw.group("value"))
                continue

            m_nb = self._match_and_parse(
                self._RULE_NUM_BANDS, clean, raw_line, lineno, data.warnings
            )
            if m_nb is not None:
                data.num_bands = int(m_nb.group("value"))
                continue

            m_spin = self._match_and_parse(
                self._RULE_SPIN, clean, raw_line, lineno, data.warnings
            )
            if m_spin is not None:
                data.spin = m_spin.group("value").lower()
                continue

        if fermi_occurrences > 1:
            msg = (
                f"Multiple fermi_energy entries ({fermi_occurrences}) found in "
                f"{source or '<lines>'}; using last value ({data.fermi_energy} eV)."
            )
            data.warnings.append(msg)
            self.logger.warning("%s", msg)

        self.logger.info(
            "Parsed .win summary: fermi_energy=%s eV, spinors=%s, num_wann=%s, num_bands=%s, warnings=%d",
            f"{data.fermi_energy:.6f}" if data.fermi_energy is not None else "None",
            data.spinors,
            data.num_wann,
            data.num_bands,
            len(data.warnings),
        )
        return data

    def read_fermi_energy(self, path: str | Path) -> float | None:
        """Return ``fermi_energy`` (in **eV**) parsed from ``path``, or ``None`` if absent."""
        return self.parse_file(path).fermi_energy


class VaspParser:
    """Defensive VASP file parser using two-stage regexes.

    Parses VASP ``OUTCAR`` files to extract the last reported ``E-fermi``
    (in **eV**) along with spin/SOC metadata (``ISPIN``, ``LNONCOLLINEAR``,
    ``LSORBIT``, and ``SAXIS``).
    """

    _RULE_E_FERMI = _RegexRule(
        name="vasp_e_fermi",
        match_re=re.compile(r"\bE-fermi\b", re.IGNORECASE),
        parse_re=re.compile(
            rf"\bE-fermi\s*:\s*(?P<value>{_FLOAT_RE})",
            re.IGNORECASE,
        ),
    )
    _RULE_ISPIN = _RegexRule(
        name="vasp_ispin",
        match_re=re.compile(r"\bISPIN\s*=", re.IGNORECASE),
        parse_re=re.compile(r"\bISPIN\s*=\s*(?P<value>[12])\b", re.IGNORECASE),
    )
    _RULE_LNONCOLLINEAR = _RegexRule(
        name="vasp_lnoncollinear",
        match_re=re.compile(r"\bLNONCOLLINEAR\s*=", re.IGNORECASE),
        parse_re=re.compile(
            r"\bLNONCOLLINEAR\s*=\s*(?P<value>\.?true\.?|\.?false\.?|[tf])\b",
            re.IGNORECASE,
        ),
    )
    _RULE_LSORBIT = _RegexRule(
        name="vasp_lsorbit",
        match_re=re.compile(r"\bLSORBIT\s*=", re.IGNORECASE),
        parse_re=re.compile(
            r"\bLSORBIT\s*=\s*(?P<value>\.?true\.?|\.?false\.?|[tf])\b",
            re.IGNORECASE,
        ),
    )
    _RULE_SAXIS = _RegexRule(
        name="vasp_saxis",
        match_re=re.compile(r"\bSAXIS\s*=", re.IGNORECASE),
        parse_re=re.compile(
            rf"\bSAXIS\s*=\s*(?P<sx>{_FLOAT_RE})\s+(?P<sy>{_FLOAT_RE})\s+(?P<sz>{_FLOAT_RE})",
            re.IGNORECASE,
        ),
    )

    def __init__(
        self,
        *,
        verbosity: int = 0,
        strict: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.verbosity = verbosity
        self.strict = strict
        self.logger = configure_logging(verbosity, logger=logger)

    def _match_and_parse(
        self,
        rule: _RegexRule,
        line: str,
        lineno: int,
        warnings_list: list[str],
    ) -> re.Match[str] | None:
        """Apply Stage-1 trigger and Stage-2 strict parse to a VASP ``OUTCAR`` line."""
        if not rule.match_re.search(line):
            return None

        self.logger.debug(
            "Line %d triggered Stage-1 rule '%s': %s",
            lineno,
            rule.name,
            line.strip(),
        )
        match = rule.parse_re.search(line)
        if match is None:
            msg = (
                f"Line {lineno}: matched Stage-1 trigger '{rule.name}' "
                f"but failed Stage-2 parse: {line.strip()!r}"
            )
            warnings_list.append(msg)
            self.logger.warning("%s", msg)
            if self.strict:
                raise VaspParseError(msg)
            return None

        self.logger.debug(
            "Line %d parsed Stage-2 rule '%s' -> %s",
            lineno,
            rule.name,
            match.groupdict(),
        )
        return match

    def parse_outcar(self, path: str | Path) -> VaspData:
        """Parse a VASP ``OUTCAR`` file from disk."""
        file_path = Path(path)
        self.logger.info("Parsing VASP OUTCAR file: %s", file_path)
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            return self.parse_outcar_lines(fh, source=file_path)

    def parse_outcar_lines(
        self,
        lines: Iterable[str],
        *,
        source: Path | None = None,
    ) -> VaspData:
        """Parse VASP ``OUTCAR`` content from any line iterable, keeping the last ``E-fermi``."""
        data = VaspData(source=source)

        for lineno, line in enumerate(lines, start=1):
            m_ef = self._match_and_parse(
                self._RULE_E_FERMI, line, lineno, data.warnings
            )
            if m_ef is not None:
                data.fermi_energy = _parse_float(m_ef.group("value"))
                data.fermi_occurrences += 1
                continue

            m_ispin = self._match_and_parse(
                self._RULE_ISPIN, line, lineno, data.warnings
            )
            if m_ispin is not None:
                data.ispin = int(m_ispin.group("value"))
                continue

            m_nc = self._match_and_parse(
                self._RULE_LNONCOLLINEAR, line, lineno, data.warnings
            )
            if m_nc is not None:
                data.lnoncollinear = _parse_bool(m_nc.group("value"))
                continue

            m_soc = self._match_and_parse(
                self._RULE_LSORBIT, line, lineno, data.warnings
            )
            if m_soc is not None:
                data.lsorbit = _parse_bool(m_soc.group("value"))
                continue

            m_saxis = self._match_and_parse(
                self._RULE_SAXIS, line, lineno, data.warnings
            )
            if m_saxis is not None:
                data.saxis = np.array(
                    [
                        _parse_float(m_saxis.group("sx")),
                        _parse_float(m_saxis.group("sy")),
                        _parse_float(m_saxis.group("sz")),
                    ],
                    dtype=np.float64,
                )
                continue

        self.logger.info(
            "Parsed VASP OUTCAR summary: fermi_energy=%s eV (occurrences=%d), "
            "ISPIN=%s, LNONCOLLINEAR=%s, LSORBIT=%s, SAXIS=%s, warnings=%d",
            f"{data.fermi_energy:.6f}" if data.fermi_energy is not None else "None",
            data.fermi_occurrences,
            data.ispin,
            data.lnoncollinear,
            data.lsorbit,
            data.saxis.tolist() if data.saxis is not None else None,
            len(data.warnings),
        )
        return data

    def parse_file(self, path: str | Path) -> VaspData:
        """Dispatch VASP file parsing by filename (currently ``OUT*`` / ``OUTCAR``)."""
        file_path = Path(path)
        if "OUT" in file_path.name:
            return self.parse_outcar(file_path)
        raise VaspParseError(
            f"Unsupported VASP file {file_path!r}: expected a filename containing 'OUT' (e.g. OUTCAR)."
        )

    def read_fermi_energy(self, path: str | Path) -> float | None:
        """Return the last ``E-fermi`` (in **eV**) parsed from ``path``, or ``None`` if absent."""
        return self.parse_file(path).fermi_energy


def find_companion_win(
    wout_path: Path | None = None,
    directory: str | Path | None = None,
) -> Path | None:
    """Locate a companion Wannier90 ``.win`` file next to ``wout_path`` or in ``directory``.

    Checks ``<wout_path.with_suffix('.win')>`` first; if absent, checks for a
    unique ``*.win`` file in the target directory. Returns ``None`` if no
    unambiguous ``.win`` file exists.
    """
    if wout_path is not None:
        candidate = Path(wout_path).with_suffix(".win")
        if candidate.is_file():
            return candidate
        search_dir = Path(wout_path).parent
    else:
        search_dir = Path(directory) if directory is not None else Path(".")

    if not search_dir.is_dir():
        return None

    wins = sorted(p for p in search_dir.glob("*.win") if p.is_file())
    if len(wins) == 1:
        return wins[0]
    return None


def infer_spin_order_from_wout(wout: WoutData) -> SpinOrder | None:
    """Heuristically infer ``"interleaved"`` vs ``"blocked"`` spinor ordering from ``.wout``.

    Compares the median Euclidean distance between paired Wannier centres for:
        - **interleaved** pairs ``(0, 1), (2, 3), ..., (N-2, N-1)``
        - **blocked** pairs ``(0, N/2), (1, N/2+1), ..., (N/2-1, N-1)``

    Returns the clearly favoured ordering when its median pair distance is
    ``< 0.25`` Å and at least 5x smaller than the alternative, otherwise ``None``.
    """
    centres = wout.wannier_centres
    if centres is None or centres.ndim != 2 or centres.shape[0] < 2 or centres.shape[0] % 2 != 0:
        return None

    half = centres.shape[0] // 2
    inter_dists = np.linalg.norm(centres[0::2] - centres[1::2], axis=1)
    block_dists = np.linalg.norm(centres[:half] - centres[half:], axis=1)

    med_inter = float(np.median(inter_dists))
    med_block = float(np.median(block_dists))

    if med_inter < 0.25 and (med_block > 5.0 * max(med_inter, 1e-6)):
        return "interleaved"
    if med_block < 0.25 and (med_inter > 5.0 * max(med_block, 1e-6)):
        return "blocked"
    return None


def resolve_spin_metadata(
    *,
    wout: WoutData | None = None,
    win: WinData | None = None,
    vasp: VaspData | None = None,
    explicit_spinors: bool | None = None,
    explicit_spin_order: SpinOrder | None = None,
    verbosity: int = 0,
    logger: logging.Logger | None = None,
) -> SpinMetadata:
    """Resolve unified :class:`SpinMetadata` across ``.win``, ``OUTCAR``, and ``.wout``.

    Precedence for ``spinors``:
        1. ``explicit_spinors`` (CLI / API override)
        2. ``win.spinors`` (Wannier90 ``spinors = .true./.false.``)
        3. ``vasp.spinors`` (VASP ``LNONCOLLINEAR`` / ``LSORBIT``)
        4. ``wout.spinors`` (Wannier90 ``.wout`` spinor markers)
        5. Default ``False``

    Logs a ``WARNING`` if two parsed files disagree on ``spinors``, or if the
    chosen ``spin_order`` disagrees with :func:`infer_spin_order_from_wout`.
    """
    log = configure_logging(verbosity, logger=logger)

    # Cross-check parsed file sources for spinor consistency.
    file_votes: list[tuple[str, bool]] = []
    if win is not None and win.spinors is not None:
        file_votes.append(("win", win.spinors))
    if vasp is not None and vasp.spinors is not None:
        file_votes.append(("outcar", vasp.spinors))
    if wout is not None and wout.spinors is not None:
        file_votes.append(("wout", wout.spinors))

    unique_vals = {val for _, val in file_votes}
    if len(unique_vals) > 1:
        summary = ", ".join(f"{src}={val}" for src, val in file_votes)
        log.warning("Conflicting spinor indicators across input files: %s.", summary)

    # Resolve spinors according to precedence.
    if explicit_spinors is not None:
        spinors = bool(explicit_spinors)
        source = "explicit"
    elif win is not None and win.spinors is not None:
        spinors = win.spinors
        source = "win"
    elif vasp is not None and vasp.spinors is not None:
        spinors = vasp.spinors
        source = "outcar"
    elif wout is not None and wout.spinors is not None:
        spinors = wout.spinors
        source = "wout"
    else:
        spinors = False
        source = "default"

    spin_order: SpinOrder | None = None
    saxis: np.ndarray | None = None
    if spinors:
        spin_order = explicit_spin_order if explicit_spin_order is not None else "interleaved"
        if spin_order not in ("interleaved", "blocked"):
            raise QMWannierIOError(
                f"Invalid spin_order {spin_order!r}; expected 'interleaved' or 'blocked'."
            )
        if wout is not None:
            inferred = infer_spin_order_from_wout(wout)
            if inferred is not None and inferred != spin_order:
                log.warning(
                    "Selected spin_order=%r disagrees with .wout Wannier centres/spreads "
                    "(which strongly suggest %r).",
                    spin_order,
                    inferred,
                )

        if vasp is not None and vasp.saxis is not None:
            norm = float(np.linalg.norm(vasp.saxis))
            saxis = vasp.saxis / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
        else:
            saxis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    meta = SpinMetadata(
        spinors=spinors,
        spin_order=spin_order,
        ispin=vasp.ispin if vasp is not None else None,
        lnoncollinear=vasp.lnoncollinear if vasp is not None else None,
        lsorbit=vasp.lsorbit if vasp is not None else None,
        saxis=saxis,
        source=source,
    )
    log.info(
        "Resolved spin metadata: spinors=%s (source=%s), spin_order=%s, "
        "ISPIN=%s, LNONCOLLINEAR=%s, LSORBIT=%s, SAXIS=%s",
        meta.spinors,
        meta.source,
        meta.spin_order,
        meta.ispin,
        meta.lnoncollinear,
        meta.lsorbit,
        np.round(meta.saxis, 4).tolist() if meta.saxis is not None else None,
    )
    return meta


def read_fermi_from_file(
    path: str | Path,
    *,
    verbosity: int = 0,
    strict: bool = False,
    logger: logging.Logger | None = None,
) -> float | None:
    """Extract Fermi energy (in **eV**) from a Wannier90 ``.win`` or VASP ``OUT*`` file.

    Format detection:
        - Extension ``.win`` -> :class:`WinParser`
        - Filename containing ``"OUT"`` -> :class:`VaspParser`

    Returns ``None`` if the file is valid but does not contain a Fermi level.
    Raises :class:`QMWannierIOError` if the file format is unrecognized.
    """
    file_path = Path(path)
    if file_path.suffix.lower() == ".win":
        return WinParser(
            verbosity=verbosity,
            strict=strict,
            logger=logger,
        ).read_fermi_energy(file_path)
    if "OUT" in file_path.name:
        return VaspParser(
            verbosity=verbosity,
            strict=strict,
            logger=logger,
        ).read_fermi_energy(file_path)
    raise QMWannierIOError(
        f"Cannot determine Fermi-level file type for {file_path!r}: "
        "expected a Wannier90 '.win' file or a VASP file containing 'OUT' (e.g., OUTCAR)."
    )


# ---------------------------------------------------------------------------
# seedname_hr.dat loader
# ---------------------------------------------------------------------------


def read_hr_dat(
    path: str | Path,
    *,
    divide_by_degeneracy: bool = True,
    spinors: bool = False,
    spin_order: SpinOrder | None = None,
    verbosity: int = 0,
    check_hermiticity: bool = True,
    hermiticity_tol: float = 1e-6,
    logger: logging.Logger | None = None,
) -> HRData:
    """Load a Wannier90 ``seedname_hr.dat`` real-space tight-binding Hamiltonian.

    Units:
        - ``r_vectors``: dimensionless integers in direct lattice basis
          (:math:`\\mathbf{R} = R_1 \\mathbf{a}_1 + R_2 \\mathbf{a}_2 + R_3 \\mathbf{a}_3`).
        - ``hoppings``: complex energies in **eV**.

    Degeneracy Convention:
        Wannier90 defines the Fourier-interpolated Bloch Hamiltonian as:

        .. math::

            H_{mn}(\\mathbf{k}) = \\sum_{\\mathbf{R}} \\frac{H_{mn}(\\mathbf{R})}{g(\\mathbf{R})} e^{i \\mathbf{k} \\cdot \\mathbf{R}}

        where :math:`g(\\mathbf{R})` is the Wigner-Seitz cell degeneracy stored
        in ``degeneracies``. **By default (``divide_by_degeneracy=True``), this
        loader divides ``hoppings`` by ``degeneracies`` immediately upon
        loading** so downstream Fourier transforms can use ``hr.hoppings``
        directly. The original integer ``degeneracies`` are preserved on
        :class:`HRData`, and un-divided values remain accessible via
        ``hr.raw_hoppings`` (or by passing ``divide_by_degeneracy=False``).

    Args:
        path: Path to ``seedname_hr.dat``.
        divide_by_degeneracy: If ``True`` (default), divide ``hoppings`` by
            ``degeneracies[:, None, None]``. Set ``False`` to keep raw values.
        verbosity: Logging verbosity (``-1`` quiet, ``0`` warning, ``1`` info, ``2`` debug).
        check_hermiticity: If ``True``, compute Hermiticity error and log a
            ``WARNING`` if it exceeds ``hermiticity_tol`` (in eV).
        hermiticity_tol: Tolerance in **eV** for the Hermiticity diagnostic.
        logger: Optional custom logger.

    Returns:
        :class:`HRData` instance containing ``r_vectors``, ``degeneracies``,
        and ``hoppings``.

    Raises:
        HRDatParseError: If the file header, degeneracy block, row count,
            Wannier indices, or ``R``-vector grouping is malformed.
    """
    log = configure_logging(verbosity, logger=logger)
    file_path = Path(path)
    log.info("Reading Wannier90 _hr.dat file: %s", file_path)

    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline()
        if not header_line:
            raise HRDatParseError(f"{file_path}: file is empty.")
        header = header_line.strip()

        num_wann_line = fh.readline()
        nrpts_line = fh.readline()
        if not num_wann_line or not nrpts_line:
            raise HRDatParseError(
                f"{file_path}: truncated header (expected num_wann and nrpts)."
            )
        try:
            num_wann = int(num_wann_line.strip())
            nrpts = int(nrpts_line.strip())
        except ValueError as exc:
            raise HRDatParseError(
                f"{file_path}: invalid num_wann/nrpts header values: "
                f"{num_wann_line.strip()!r}, {nrpts_line.strip()!r}"
            ) from exc

        if num_wann <= 0 or nrpts <= 0:
            raise HRDatParseError(
                f"{file_path}: num_wann ({num_wann}) and nrpts ({nrpts}) must be positive."
            )

        resolved_spin_order: SpinOrder | None = None
        if spinors:
            if num_wann % 2 != 0:
                raise HRDatParseError(
                    f"{file_path}: spinor Hamiltonian requires even num_wann, got {num_wann}."
                )
            resolved_spin_order = spin_order if spin_order is not None else "interleaved"
            if resolved_spin_order not in ("interleaved", "blocked"):
                raise HRDatParseError(
                    f"{file_path}: invalid spin_order {resolved_spin_order!r}; "
                    "expected 'interleaved' or 'blocked'."
                )

        log.debug("Header=%r, num_wann=%d, nrpts=%d", header, num_wann, nrpts)

        # Read exactly nrpts integer degeneracies regardless of line wrapping (15/line standard).
        degen_values: list[int] = []
        while len(degen_values) < nrpts:
            line = fh.readline()
            if not line:
                raise HRDatParseError(
                    f"{file_path}: unexpected EOF while reading degeneracies "
                    f"(got {len(degen_values)} of {nrpts})."
                )
            stripped = line.strip()
            if not stripped:
                continue
            tokens = stripped.split()
            try:
                degen_values.extend(int(tok) for tok in tokens)
            except ValueError as exc:
                raise HRDatParseError(
                    f"{file_path}: non-integer degeneracy token in line: {stripped!r}"
                ) from exc

        if len(degen_values) != nrpts:
            raise HRDatParseError(
                f"{file_path}: expected {nrpts} degeneracy values, "
                f"but read {len(degen_values)} before matrix body."
            )

        degeneracies = np.asarray(degen_values, dtype=np.int64)
        if np.any(degeneracies <= 0):
            raise HRDatParseError(
                f"{file_path}: all Wigner-Seitz degeneracies must be >= 1."
            )

        # Read remaining numeric body in one vectorized pass.
        body_text = fh.read()

    if "D" in body_text or "d" in body_text:
        body_text = body_text.replace("D", "E").replace("d", "e")

    flat = np.fromstring(body_text, dtype=np.float64, sep=" ")
    expected_rows = nrpts * num_wann * num_wann
    expected_values = expected_rows * 7

    if flat.size != expected_values:
        raise HRDatParseError(
            f"{file_path}: expected {expected_rows} rows ({expected_values} numbers) "
            f"for nrpts={nrpts}, num_wann={num_wann}, but parsed {flat.size} numbers."
        )

    table = flat.reshape(expected_rows, 7)

    # Validate integer columns (R1, R2, R3, m, n).
    int_cols_float = table[:, :5]
    int_cols = np.rint(int_cols_float).astype(np.int64)
    if not np.all(int_cols_float == int_cols):
        raise HRDatParseError(
            f"{file_path}: non-integer values detected in (R1, R2, R3, m, n) columns."
        )

    block_size = num_wann * num_wann
    r_blocks = int_cols[:, :3].reshape(nrpts, block_size, 3)

    # Verify each R-block has a constant (R1, R2, R3) so degeneracies[ir] maps unambiguously.
    r_vectors = r_blocks[:, 0, :].copy()
    if not np.all(r_blocks == r_vectors[:, np.newaxis, :]):
        raise HRDatParseError(
            f"{file_path}: matrix rows are not grouped into contiguous blocks of "
            f"{block_size} entries per R-vector."
        )

    # Verify R-vectors are unique across blocks.
    if np.unique(r_vectors, axis=0).shape[0] != nrpts:
        raise HRDatParseError(
            f"{file_path}: duplicate R-vector blocks detected in matrix body."
        )

    m_idx = int_cols[:, 3].reshape(nrpts, block_size) - 1
    n_idx = int_cols[:, 4].reshape(nrpts, block_size) - 1
    if (
        np.any(m_idx < 0)
        or np.any(m_idx >= num_wann)
        or np.any(n_idx < 0)
        or np.any(n_idx >= num_wann)
    ):
        raise HRDatParseError(
            f"{file_path}: Wannier indices (m, n) out of range 1..{num_wann}."
        )

    # Verify each R-block contains every (m, n) pair exactly once (order-independent).
    pair_ids = m_idx * num_wann + n_idx
    expected_pairs = np.arange(block_size, dtype=np.int64)
    if not np.all(np.sort(pair_ids, axis=1) == expected_pairs[np.newaxis, :]):
        raise HRDatParseError(
            f"{file_path}: missing or duplicate (m, n) matrix elements inside an R-block."
        )

    re_vals = table[:, 5].reshape(nrpts, block_size)
    im_vals = table[:, 6].reshape(nrpts, block_size)

    hoppings = np.empty((nrpts, num_wann, num_wann), dtype=np.complex128)
    r_indices = np.arange(nrpts, dtype=np.int64)[:, np.newaxis]
    hoppings[r_indices, m_idx, n_idx] = re_vals + 1j * im_vals

    # -----------------------------------------------------------------------
    # Degeneracy scaling (see docstring "Degeneracy Convention").
    # Divided here by default so downstream Fourier sums use `hr.hoppings`
    # directly. Change `divide_by_degeneracy` default or pass False to retain
    # raw H_mn(R) values.
    # -----------------------------------------------------------------------
    if divide_by_degeneracy:
        hoppings = hoppings / degeneracies[:, np.newaxis, np.newaxis]
        log.debug("Divided hoppings by Wigner-Seitz degeneracies g(R).")
    else:
        log.debug("Retained raw hoppings without dividing by degeneracies g(R).")

    hr = HRData(
        header=header,
        num_wann=num_wann,
        nrpts=nrpts,
        r_vectors=r_vectors,
        degeneracies=degeneracies,
        hoppings=hoppings,
        degeneracy_applied=divide_by_degeneracy,
        spinors=spinors,
        spin_order=resolved_spin_order,
        source=file_path,
        unit="eV",
    )

    if check_hermiticity:
        herm_err = hr.max_hermiticity_error()
        log.debug("Max Hermiticity error: %.3e eV", herm_err)
        if herm_err > hermiticity_tol:
            log.warning(
                "%s: Hermiticity error %.3e eV exceeds tolerance %.3e eV.",
                file_path,
                herm_err,
                hermiticity_tol,
            )

    log.info(
        "Loaded _hr.dat summary: num_wann=%d (orbitals=%d), nrpts=%d, "
        "spinors=%s, spin_order=%s, degeneracy_applied=%s, r_zero_index=%s",
        hr.num_wann,
        hr.num_orbitals,
        hr.nrpts,
        hr.spinors,
        hr.spin_order,
        hr.degeneracy_applied,
        hr.r_zero_index,
    )
    return hr


# ---------------------------------------------------------------------------
# Auto-generated standalone library script helper (script.py / script_N.py)
# ---------------------------------------------------------------------------


def _default_repo_root() -> Path:
    """Return the local ``qm-wannier`` repository root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_script_output_path(
    directory: str | Path = ".",
    *,
    base_name: str = "script",
    extension: str = ".py",
    logger: logging.Logger | None = None,
) -> tuple[Path, bool]:
    """Choose ``script.py`` (or sequential ``script_1.py``, ``script_2.py``, ...) in ``directory``.

    If ``script.py`` already exists, finds the lowest unused sequential suffix
    and logs a ``WARNING`` hinting that ``--no-code`` disables auto-generation.

    Returns:
        ``(output_path, used_sequential_name)``.
    """
    out_dir = Path(directory)
    primary = out_dir / f"{base_name}{extension}"
    if not primary.exists():
        return primary, False

    idx = 1
    while True:
        candidate = out_dir / f"{base_name}_{idx}{extension}"
        if not candidate.exists():
            if logger is not None:
                logger.warning(
                    "%r already exists; writing auto-generated script to %r instead. "
                    "Use --no-code to disable automatic script generation.",
                    primary.name,
                    candidate.name,
                )
            return candidate, True
        idx += 1


def _format_fermi_input_literal(fermi_input: float | str | Path | None) -> str:
    """Format the ``fermi=...`` input argument for ``load_calculation_inputs``."""
    if fermi_input is None:
        return "None"
    if isinstance(fermi_input, (int, float)) and not isinstance(fermi_input, bool):
        return repr(float(fermi_input))
    raw = str(fermi_input)
    try:
        return repr(float(raw))
    except ValueError:
        return repr(raw)


def _format_fermi_source_comment(
    fermi_input: float | str | Path | None,
    fermi_energy_known: bool,
) -> str:
    """Build a short human-readable comment explaining where ``fermi_energy`` came from."""
    if not fermi_energy_known:
        return "Fermi energy in eV (default; not found in inputs — edit if needed)"
    if fermi_input is None:
        return "Fermi energy in eV (from .wout)"
    raw = str(fermi_input)
    try:
        float(raw)
        return "Fermi energy in eV (explicit value)"
    except ValueError:
        return f"Fermi energy in eV (resolved from {raw})"


def render_workflow_script(
    command: Literal[
        "bands",
        "fermi2D",
        "fermi3D",
        "nesting1D",
        "lindhard1D",
        "nesting2D",
        "lindhard2D",
    ],
    *,
    wout: str | Path | None = None,
    hr_path: str | Path | None = None,
    input_bxsf_path: str | Path | None = None,
    input_fs_path: str | Path | None = None,
    fermi_input: float | str | Path | None = None,
    fermi_energy: float = 0.0,
    fermi_energy_known: bool = True,
    strict: bool = False,
    spinors: bool | None = None,
    spin_order: SpinOrder | None = None,
    divide_by_degeneracy: bool = True,
    verbosity: int = 0,
    # bands / response1D-specific options
    kpath: str | None = None,
    num_ticks: int = 50,
    energy_limits: tuple[float, float] = (-4.0, 4.0),
    # fermi2D / response2D-specific options
    fixed_axis: Literal["kx", "ky", "kz"] = "kz",
    fixed_value: float = 0.0,
    gamma_centered: bool = False,
    bz: bool = False,
    grid: tuple[int, int] = (61, 61),
    fermi_velocity: bool = False,
    # fermi3D-specific options
    grid3d: tuple[int, int, int] = (31, 31, 31),
    refine: tuple[int, int, int] = (0, 0, 0),
    shell_window: float | None = None,
    elev: float = 30.0,
    azim: float = -60.0,
    bxsf_path: str | Path | None = None,
    out_fs_path: str | Path | None = None,
    all_bands: bool = False,
    no_plot: bool = False,
    tr_symm: bool | None = None,
    use_sym: bool = True,
    # response1D / response2D-specific options
    smearing: float = 0.05,
    eta: float = 0.0,
    energy_window: float | None = None,
    y_limits: tuple[float, float] | None = None,
    qgrid: tuple[int, int] = (51, 51),
    vmax: float | None = None,
    weighting: str = "gaussian",
    # shared plotting options
    wf: Sequence[int] | None = None,
    colormap: str = "viridis",
    color_limits: tuple[float, float] | None = None,
    savefig: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> str:
    """Render a standalone, physicist-friendly Python script reproducing a CLI workflow."""
    if command not in (
        "bands",
        "fermi2D",
        "fermi3D",
        "nesting1D",
        "lindhard1D",
        "nesting2D",
        "lindhard2D",
    ):
        raise QMWannierIOError(
            "Auto-generated scripts are supported for 'bands', 'fermi2D', 'fermi3D', "
            f"'nesting1D', 'lindhard1D', 'nesting2D', and 'lindhard2D', got {command!r}."
        )

    install_dir = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    wout_lit = repr(str(wout)) if wout is not None else "None"
    hr_lit = f"Path({str(hr_path)!r})" if hr_path is not None else "None"
    in_bxsf_lit = f"Path({str(input_bxsf_path)!r})" if input_bxsf_path is not None else "None"
    in_fs_lit = f"Path({str(input_fs_path)!r})" if input_fs_path is not None else "None"
    fermi_in_lit = _format_fermi_input_literal(fermi_input)
    fermi_comment = _format_fermi_source_comment(fermi_input, fermi_energy_known)
    wf_lit = repr([int(i) for i in wf]) if wf is not None else "None"
    savefig_lit = repr(str(savefig)) if savefig is not None else "None"
    clim_lit = (
        repr((float(color_limits[0]), float(color_limits[1])))
        if color_limits is not None
        else "None"
    )

    shell_win_lit = repr(float(shell_window)) if shell_window is not None else "None"
    if command == "bands":
        import_symbols = (
            "        BandPlotConfig,\n"
            "        BandsWorkflow,\n"
            "        configure_logging,\n"
            "        load_calculation_inputs,\n"
        )
        intro_comment = (
            "# This standalone Python script reproduces your band-structure calculation\n"
            "# using `qm_wannier` as a library. Because diagonalizing H(k) in `wf.run()`\n"
            "# is separated from plotting in `wf.plot()`, you can call `wf.plot(...)`\n"
            "# repeatedly below with different Wannier orbitals, energy windows, or\n"
            "# colormaps without repeating the heavy calculation.\n"
        )
        elim_lit = repr((float(energy_limits[0]), float(energy_limits[1])))
        default_fig_name = "bands.png"
        example_tweaks = (
            '#   ax.set_title("Custom band structure", fontsize=14)\n'
            "#   ax.set_ylim(-2.0, 2.0)\n"
            "#   fig.set_size_inches(6.5, 4.5)\n"
        )
        workflow_block = f"""# 3. Configure the tight-binding Hamiltonian input
config = BandPlotConfig(
    wout=wout,
    spin_metadata=spin_meta,
    hr_path={hr_lit},
    fermi_energy=fermi_energy,
    divide_by_degeneracy={divide_by_degeneracy!r},  # Divide H(R) by Wigner-Seitz degeneracy g(R)
    verbosity={int(verbosity)!r},
)

# 4. Set up the workflow and diagonalize H(k) along the high-symmetry k-path
#    (Heavy step: you only need to re-run this if you change `kpath` or `num_ticks`.)
wf = BandsWorkflow(config, logger=logger)
wf.run(
    kpath={kpath!r},  # High-symmetry path; separate disconnected segments with spaces
    num_ticks={int(num_ticks)!r},  # k-points along the reference leg (increase for smoother curves)
    keep_eigenvectors=True,  # Needed to change `wf` projections in plot() without re-running
)

# 5. Build the band-structure figure (returned as Matplotlib `fig, ax` for fine-tuning)
#    Tip: Duplicate or modify wf.plot(...) to test other Wannier orbitals, energy windows,
#    or Fermi shifts instantly using the cached data in `wf.result`.
fig, ax = wf.plot(
    wf={wf_lit},  # 1-based Wannier indices (e.g. [30, 46, 48] or "1-6"); None = plain bands
    energy_limits={elim_lit},  # Y-axis window (E_min, E_max) in eV relative to E_F
    fermi_energy={float(fermi_energy)!r},  # {fermi_comment}
    colormap={str(colormap)!r},  # Matplotlib colormap (e.g. "viridis", "plasma", "coolwarm", "jet")
    color_limits={clim_lit},  # Colorbar saturation limits (cmin, cmax) for orbital weight
    show=False,  # Defer displaying/saving so you can customize `fig` and `ax` below
)
"""
    elif command == "fermi2D":
        import_symbols = (
            "        Fermi2DConfig,\n"
            "        Fermi2DWorkflow,\n"
            "        configure_logging,\n"
            "        load_calculation_inputs,\n"
        )
        intro_comment = (
            "# This standalone Python script reproduces your 2D Fermi-surface calculation\n"
            "# using `qm_wannier` as a library. Because diagonalizing H(k) on the 2D mesh\n"
            "# in `wf_f2d.run()` is separated from plotting in `wf_f2d.plot()`, you can\n"
            "# adjust the Fermi energy, colormap, or projections below without re-running.\n"
        )
        keep_evecs = bool(wf is not None or fermi_velocity)
        grid_lit = repr((int(grid[0]), int(grid[1])))
        default_fig_name = "fermi2d.png"
        example_tweaks = (
            '#   ax.set_title("Custom 2D Fermi surface", fontsize=14)\n'
            '#   ax.set_xlabel(r"$k_x$", fontsize=13)\n'
            "#   fig.set_size_inches(6.0, 6.0)\n"
        )
        workflow_block = f"""# 3. Configure the tight-binding Hamiltonian input
config = Fermi2DConfig(
    wout=wout,
    spin_metadata=spin_meta,
    hr_path={hr_lit},
    fermi_energy=fermi_energy,
    divide_by_degeneracy={divide_by_degeneracy!r},  # Divide H(R) by Wigner-Seitz degeneracy g(R)
    verbosity={int(verbosity)!r},
)

# 4. Set up the workflow and diagonalize H(k) on the 2D reciprocal plane
#    (Heavy step: only re-run this if you change the plane, BZ mode, or grid resolution.)
wf_f2d = Fermi2DWorkflow(config, logger=logger)
wf_f2d.run(
    fixed_axis={fixed_axis!r},  # Plane normal axis: "kx", "ky", or "kz"
    fixed_value={float(fixed_value)!r},  # Fractional coordinate along fixed_axis
    gamma_centered={bool(gamma_centered)!r},  # True: [-0.5, 0.5]^2 centered at Gamma; False: [0, 1]^2
    bz={bool(bz)!r},  # True: clip to exact 1st Brillouin zone (Ang^-1); False: fractional box
    grid={grid_lit},  # 2D k-mesh resolution (nx, ny)
    keep_eigenvectors={keep_evecs!r},  # Set True to switch `wf` or `fermi_velocity` in plot() without re-running (uses more RAM)
)

# 5. Build the 2D Fermi-surface figure (returned as Matplotlib `fig, ax` for fine-tuning)
#    Tip: Call wf_f2d.plot(...) again with a shifted `fermi_energy` (e.g. doping study)
#    or different `wf` / `fermi_velocity` (when keep_eigenvectors=True) without re-diagonalizing.
fig, ax = wf_f2d.plot(
    wf={wf_lit},  # 1-based Wannier indices (e.g. [30, 46, 48] or "1-6"); mutually exclusive with fermi_velocity=True
    fermi_velocity={bool(fermi_velocity)!r},  # True: color contours by |grad_k E| (eV*Ang); mutually exclusive with `wf`
    fermi_energy={float(fermi_energy)!r},  # {fermi_comment}
    colormap={str(colormap)!r},  # Matplotlib colormap (e.g. "viridis", "plasma", "inferno", "jet")
    color_limits={clim_lit},  # Colorbar (cmin, cmax); None = auto for velocity or (0.0, 1.0) for orbital weight
    show=False,  # Defer displaying/saving so you can customize `fig` and `ax` below
)
"""
    elif command == "fermi3D":
        import_symbols = (
            "        Fermi3DConfig,\n"
            "        Fermi3DWorkflow,\n"
            "        configure_logging,\n"
            "        load_calculation_inputs,\n"
        )
        intro_comment = (
            "# This standalone Python script reproduces your 3D Fermi-surface calculation\n"
            "# using `qm_wannier` as a library. Because diagonalizing H(k) on the 3D mesh\n"
            "# in `wf_f3d.run()` is separated from exporting (.bxsf) and plotting, you can\n"
            "# shift E_F, toggle --bz, or adjust camera angles without re-diagonalizing.\n"
        )
        grid3d_lit = repr((int(grid3d[0]), int(grid3d[1]), int(grid3d[2])))
        refine_lit = repr((int(refine[0]), int(refine[1]), int(refine[2])))
        default_fig_name = "fermi3d.png"
        example_tweaks = (
            '#   ax.set_title("Custom 3D Fermi surface", fontsize=14)\n'
            "#   ax.view_init(elev=25, azim=-45)\n"
            "#   fig.set_size_inches(7.5, 6.5)\n"
        )
        bxsf_block = ""
        if bxsf_path is not None:
            bxsf_lit = repr(str(bxsf_path))
            bxsf_block = (
                f"\n# Export coarse 3D grid to XCrySDen / Wannier90 .bxsf format\n"
                f"wf_f3d.export_bxsf(\n"
                f"    {bxsf_lit},\n"
                f"    fermi_energy={float(fermi_energy)!r},  # {fermi_comment}\n"
                f"    only_crossing={not bool(all_bands)!r},  # Set False to write all num_wann bands\n"
                f")\n"
            )
        elif input_fs_path is None:
            bxsf_block = (
                "\n# Optional: export coarse 3D grid to XCrySDen / FermiSurfer .bxsf:\n"
                f"# wf_f3d.export_bxsf('fermi3d.bxsf', fermi_energy={float(fermi_energy)!r}, only_crossing=True)\n"
            )

        out_fs_block = ""
        if out_fs_path is not None:
            out_fs_lit = repr(str(out_fs_path))
            out_fs_block = (
                f"\n# Save the sparse refined Fermi3DShell to compressed .npz\n"
                f"wf_f3d.save_shell({out_fs_lit})\n"
            )
        elif refine[0] >= 1 or input_fs_path is not None:
            out_fs_block = (
                "\n# Optional: save the sparse refined Fermi3DShell to .npz for fast reuse:\n"
                "# wf_f3d.save_shell('fermi3d_shell.npz')\n"
            )

        plot_call = f"""# 5. Build the 3D Fermi-surface figure (returned as Matplotlib `fig, ax` for fine-tuning)
#    Tip: You can shift `fermi_energy`, change `bz` / `gamma_centered`, or adjust `elev`/`azim`
#    without re-diagonalizing. Access extracted triangle meshes via `wf_f3d.shell.meshes` (refined)
#    or `wf_f3d.result.meshes` (coarse).
fig, ax = wf_f3d.plot(
    wf={wf_lit},  # 1-based Wannier indices (e.g. [30, 46, 48] or "1-6"); mutually exclusive with fermi_velocity=True
    fermi_velocity={bool(fermi_velocity)!r},  # True: color sheets by |grad_k E| (eV*Ang); mutually exclusive with `wf`
    fermi_energy={float(fermi_energy)!r},  # {fermi_comment}
    bz={bool(bz)!r},  # True: clip to exact 1st Brillouin zone (Ang^-1); False: fractional box
    gamma_centered={bool(gamma_centered)!r},  # Used when bz=False: True=[-0.5, 0.5]^3, False=[0, 1]^3
    elev={float(elev)!r},  # 3D camera elevation angle in degrees
    azim={float(azim)!r},  # 3D camera azimuth angle in degrees
    colormap={str(colormap)!r},  # Matplotlib colormap (e.g. "viridis", "plasma", "inferno", "jet")
    color_limits={clim_lit},  # Colorbar (cmin, cmax); None = auto for velocity or (0.0, 1.0) for orbital weight
    show=False,  # Defer displaying/saving so you can customize `fig` and `ax` below
)
"""
        if no_plot:
            plot_call = (
                "# 5. Plotting was skipped (--no-plot). Uncomment below to plot with Matplotlib 3D:\n"
                + "".join(f"# {line}\n" for line in plot_call.splitlines()[4:])
            )

        workflow_block = f"""# 3. Configure the tight-binding Hamiltonian, .bxsf, or .npz refined shell input
#    Note: Passing `wf_raw` or `fermi_velocity=True` here computes weights/velocities on the fly
#    during `run()` without keeping full 3D eigenvectors in RAM.
config = Fermi3DConfig(
    wout=wout,
    spin_metadata=spin_meta,
    hr_path={hr_lit},
    input_bxsf_path={in_bxsf_lit},
    input_fs_path={in_fs_lit},
    fermi_energy=fermi_energy,
    wf_raw={wf_lit},
    fermi_velocity={bool(fermi_velocity)!r},
    divide_by_degeneracy={divide_by_degeneracy!r},  # Divide H(R) by Wigner-Seitz degeneracy g(R)
    verbosity={int(verbosity)!r},
)

# 4. Set up the workflow and diagonalize H(k) on the 3D mesh (or load .bxsf / .npz)
#    Set refine=(N, N, N) (N >= 1) to build a sparse fine-voxel shell around E_F.
wf_f3d = Fermi3DWorkflow(config, logger=logger)
wf_f3d.run(
    grid={grid3d_lit},  # Coarse 3D k-mesh resolution (nx, ny, nz)
    refine={refine_lit},  # (0, 0, 0) = disabled; (N, N, N) with N >= 1 = sparse active-voxel refinement
    shell_window={shell_win_lit},  # None = auto (curvature-aware); or float half-window (eV) around E_F
    keep_eigenvectors=False,  # Keep False to save RAM on 3D grids; set True to re-project wf/velocity in plot()
    tr_symm={tr_symm!r},  # None = auto-detect time-reversal symmetry (2x speedup); True/False to override
    use_sym={bool(use_sym)!r},  # True = apply easy crystal symmetries via spglib; False = disable crystal symmetries (--no-sym)
)
{bxsf_block}{out_fs_block}
{plot_call}"""
    elif command in ("nesting1D", "lindhard1D"):
        is_nesting = command == "nesting1D"
        mode_str = "nesting" if is_nesting else "lindhard"
        wf_cls = "Nesting1DWorkflow" if is_nesting else "Lindhard1DWorkflow"
        wf_var = "wf_nest" if is_nesting else "wf_lind"
        import_symbols = (
            "        Response1DConfig,\n"
            f"        {wf_cls},\n"
            "        configure_logging,\n"
            "        load_calculation_inputs,\n"
        )
        qty_desc = (
            "bare Fermi-surface nesting function xi(q)"
            if is_nesting
            else "bare static Lindhard polarizability chi_0(q)"
        )
        intro_comment = (
            f"# This standalone Python script reproduces your 1D {qty_desc}\n"
            "# using `qm_wannier` as a library. Because the 3D energy grid is cached on\n"
            f"# `{wf_var}.fermi3d_result`, you can re-run `{wf_var}.run(qpath=..., smearing=..., fermi_energy=...)`\n"
            "# repeatedly without re-diagonalizing the 3D Fermi surface.\n"
        )
        grid3d_lit = repr((int(grid3d[0]), int(grid3d[1]), int(grid3d[2])))
        ylim_lit = (
            repr((float(y_limits[0]), float(y_limits[1])))
            if y_limits is not None
            else "None"
        )
        default_fig_name = f"{command}.png"
        example_tweaks = (
            f'#   ax.set_title("Custom {command}", fontsize=14)\n'
            "#   ax.set_ylim(0.0, None)\n"
            "#   fig.set_size_inches(7.5, 4.8)\n"
        )
        extra_cfg_lines = (
            f"    input_fs_path={in_fs_lit},\n"
            if is_nesting
            else ""
        )
        refine_lit = repr((int(refine[0]), int(refine[1]), int(refine[2])))
        extra_run_lines = (
            (
                f"    refine={refine_lit},  # (0, 0, 0) = coarse grid; (N, N, N) with N >= 1 = sparse shell + 3D FFT\n"
                f"    shell_window={shell_win_lit},  # None = auto (4.5*sigma + curvature / 0 + curvature); or float in eV\n"
                f"    weighting={weighting!r},  # 'gaussian' (broadened by smearing) or 'geometric' (exact sigma -> 0 MT)\n"
            )
            if is_nesting
            else (
                f"    eta={float(eta)!r},  # Optional Lorentzian broadening eta in eV (0.0 = exact static limit)\n"
                f"    energy_window={energy_window!r},  # Optional +/- ewin (eV) band cutoff around E_F; None = all bands\n"
            )
        )
        save_fs_block = ""
        if is_nesting and out_fs_path is not None:
            save_fs_block = f"\n# Save the sparse refined Fermi3DShell to compressed .npz\n{wf_var}.save_shell({str(out_fs_path)!r})\n"
        smear_comment = (
            "Gaussian delta-function broadening sigma in eV (ignored for weighting='geometric')"
            if is_nesting
            else "Fermi-Dirac thermal smearing k_B*T in eV (0.025 eV ~ 290 K)"
        )
        smear_run_line = (
            ""
            if (is_nesting and weighting == "geometric")
            else f"    smearing={float(smearing)!r},  # {smear_comment}\n"
        )
        workflow_block = f"""# 3. Configure the 1D response calculation (--hr, --in-bxsf, or --in-fs for nesting)
config = Response1DConfig(
    mode={mode_str!r},
    wout=wout,
    spin_metadata=spin_meta,
    hr_path={hr_lit},
    input_bxsf_path={in_bxsf_lit},
{extra_cfg_lines}    fermi_energy=fermi_energy,
    divide_by_degeneracy={divide_by_degeneracy!r},
    verbosity={int(verbosity)!r},
)

# 4. Compute the 1D response along the high-symmetry q-path
#    (The 3D Fermi surface / shell & 3D FFT grid are cached on `{wf_var}` for fast re-runs.)
{wf_var} = {wf_cls}(config, logger=logger)
{wf_var}.run(
    qpath={kpath!r},  # High-symmetry q-path; separate disconnected segments with spaces
    num_ticks={int(num_ticks)!r},  # q-points along the reference leg
    fermi_energy={float(fermi_energy)!r},  # {fermi_comment}
{smear_run_line}{extra_run_lines}    grid={grid3d_lit},  # Coarse 3D k-mesh used when computing from hr_path
    tr_symm={tr_symm!r},  # None = auto-detect time-reversal symmetry; True/False to override
    use_sym={bool(use_sym)!r},  # True = apply easy spglib crystal symmetries; False = --no-sym
)
{save_fs_block}
# 5. Build the 1D response plot (reuses BandStructurePlotter; returns Matplotlib `fig, ax`)
fig, ax = {wf_var}.plot(
    y_limits={ylim_lit},  # Optional (ymin, ymax); None = auto-scaled
    show=False,  # Defer displaying/saving so you can customize `fig` and `ax` below
)
"""
    else:
        is_nesting = command == "nesting2D"
        mode_str = "nesting" if is_nesting else "lindhard"
        wf_cls = "Nesting2DWorkflow" if is_nesting else "Lindhard2DWorkflow"
        wf_var = "wf_nest2d" if is_nesting else "wf_lind2d"
        import_symbols = (
            "        Response2DConfig,\n"
            f"        {wf_cls},\n"
            "        configure_logging,\n"
            "        load_calculation_inputs,\n"
        )
        qty_desc = (
            "2D bare Fermi-surface nesting map xi(q)"
            if is_nesting
            else "2D bare static Lindhard polarizability map chi_0(q)"
        )
        intro_comment = (
            f"# This standalone Python script reproduces your {qty_desc}\n"
            "# using `qm_wannier` as a library. Both the 3D k-mesh / sparse shell and\n"
            f"# 3D FFT grid are cached on `{wf_var}`, so sweeping planes, `vmax`, or `colormap`\n"
            "# requires zero re-diagonalization.\n"
        )
        grid3d_lit = repr((int(grid3d[0]), int(grid3d[1]), int(grid3d[2])))
        qgrid_lit = repr((int(qgrid[0]), int(qgrid[1])))
        vmax_lit = repr(float(vmax)) if vmax is not None else "None"
        default_fig_name = f"{command}.png"
        example_tweaks = (
            f'#   ax.set_title("Custom {command}", fontsize=14)\n'
            "#   fig.set_size_inches(6.8, 6.0)\n"
        )
        extra_cfg_lines = (
            f"    input_fs_path={in_fs_lit},\n"
            if is_nesting
            else ""
        )
        refine_lit = repr((int(refine[0]), int(refine[1]), int(refine[2])))
        extra_run_lines = (
            (
                f"    refine={refine_lit},  # (0, 0, 0) = coarse grid; (N, N, N) with N >= 1 = sparse shell + 3D FFT\n"
                f"    shell_window={shell_win_lit},  # None = auto (4.5*sigma + curvature / 0 + curvature); or float in eV\n"
                f"    weighting={weighting!r},  # 'gaussian' (broadened by smearing) or 'geometric' (exact sigma -> 0 MT)\n"
            )
            if is_nesting
            else (
                f"    eta={float(eta)!r},  # Optional Lorentzian broadening eta in eV (0.0 = exact static limit)\n"
                f"    energy_window={energy_window!r},  # Optional +/- ewin (eV) band cutoff around E_F; None = all bands\n"
            )
        )
        save_fs_block = ""
        if is_nesting and out_fs_path is not None:
            save_fs_block = f"\n# Save the sparse refined Fermi3DShell to compressed .npz\n{wf_var}.save_shell({str(out_fs_path)!r})\n"
        smear_comment = (
            "Gaussian delta-function broadening sigma in eV (ignored for weighting='geometric')"
            if is_nesting
            else "Fermi-Dirac thermal smearing k_B*T in eV (0.025 eV ~ 290 K)"
        )
        smear_run_line = (
            ""
            if (is_nesting and weighting == "geometric")
            else f"    smearing={float(smearing)!r},  # {smear_comment}\n"
        )
        workflow_block = f"""# 3. Configure the 2D response calculation (--hr, --in-bxsf, or --in-fs for nesting)
config = Response2DConfig(
    mode={mode_str!r},
    wout=wout,
    spin_metadata=spin_meta,
    hr_path={hr_lit},
    input_bxsf_path={in_bxsf_lit},
{extra_cfg_lines}    fermi_energy=fermi_energy,
    divide_by_degeneracy={divide_by_degeneracy!r},
    verbosity={int(verbosity)!r},
)

# 4. Compute the 2D response map on the selected q-plane
{wf_var} = {wf_cls}(config, logger=logger)
{wf_var}.run(
    fixed_axis={fixed_axis!r},  # Plane normal axis: "kx" (qx), "ky" (qy), or "kz" (qz)
    fixed_value={float(fixed_value)!r},  # Fractional coordinate along fixed_axis
    gamma_centered={bool(gamma_centered)!r},  # True: [-0.5, 0.5]^2; False: [0, 1]^2
    bz={bool(bz)!r},  # True: clip to exact 1st Brillouin zone (Ang^-1); False: fractional box
    qgrid={qgrid_lit},  # 2D q-plane resolution (nqx, nqy)
    grid={grid3d_lit},  # Coarse 3D k-mesh used with hr_path
    fermi_energy={float(fermi_energy)!r},  # {fermi_comment}
{smear_run_line}{extra_run_lines}    tr_symm={tr_symm!r},  # Overall switch for TRS / q <-> -q inversion
    use_sym={bool(use_sym)!r},  # Overall switch for crystal symmetries (--no-sym disables)
)
{save_fs_block}
# 5. Build the 2D response heatmap (vmin is always 0.0; adjust `vmax` to suppress the Gamma peak)
fig, ax = {wf_var}.plot(
    colormap={str(colormap)!r},  # Any Matplotlib colormap (e.g. "viridis", "inferno", "plasma", "jet")
    vmax={vmax_lit},  # Upper color limit (None = auto max; minimum is always 0.0)
    show=False,  # Defer displaying/saving so you can customize `fig` and `ax` below
)
"""

    if command == "fermi3D" and no_plot:
        finalize_block = (
            "# 6. Uncomment if you enabled Matplotlib 3D plotting above:\n"
            "# plt.show()\n"
        )
    elif savefig is not None:
        finalize_block = (
            "# 6. Fine-tune and save (or display) the figure with Matplotlib\n"
            "# Example tweaks (uncomment and edit as needed):\n"
            f"{example_tweaks}"
            f"fig.savefig({savefig_lit}, dpi=300, bbox_inches=\"tight\")\n"
            "# plt.show()  # Uncomment to open an interactive window instead of only saving\n"
        )
    else:
        finalize_block = (
            "# 6. Fine-tune and display (or save) the figure with Matplotlib\n"
            "# Example tweaks (uncomment and edit as needed):\n"
            f"{example_tweaks}"
            f'#   fig.savefig({default_fig_name!r}, dpi=300, bbox_inches="tight")\n'
            "plt.show()\n"
        )

    return f"""#!/usr/bin/env python3
# qm-wannier auto-generated script
#
{intro_comment}
from pathlib import Path

import matplotlib.pyplot as plt

try:
    from qm_wannier import (
{import_symbols}    )
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Could not import 'qm_wannier'. Install it into your active Python environment with:\\n"
        "  cd {install_dir} && pip install -e ."
    ) from exc


# 1. Logging verbosity: -1=quiet (ERROR), 0=default (WARNING), 1=info (-v), 2=debug (-vv)
logger = configure_logging(verbosity={int(verbosity)!r})

# 2. Load crystal structure (.wout), companion .win, Fermi source, and spin/SOC metadata
wout, fermi_energy, spin_meta = load_calculation_inputs(
    wout={wout_lit},  # Path to .wout file, or None to auto-search './'
    fermi={fermi_in_lit},  # Path to OUTCAR / .win, a float (eV), or None
    strict={bool(strict)!r},
    spinors={spinors!r},  # None = auto-detect SOC; set True/False to override
    spin_order={spin_order!r},  # None = auto ('interleaved' or 'blocked')
    verbosity={int(verbosity)!r},
    logger=logger,
)

{workflow_block}
{finalize_block}"""


def write_workflow_script(
    command: Literal[
        "bands",
        "fermi2D",
        "fermi3D",
        "nesting1D",
        "lindhard1D",
        "nesting2D",
        "lindhard2D",
    ],
    *,
    directory: str | Path = ".",
    wout: str | Path | None = None,
    hr_path: str | Path | None = None,
    input_bxsf_path: str | Path | None = None,
    input_fs_path: str | Path | None = None,
    fermi_input: float | str | Path | None = None,
    fermi_energy: float = 0.0,
    fermi_energy_known: bool = True,
    strict: bool = False,
    spinors: bool | None = None,
    spin_order: SpinOrder | None = None,
    divide_by_degeneracy: bool = True,
    verbosity: int = 0,
    kpath: str | None = None,
    num_ticks: int = 50,
    energy_limits: tuple[float, float] = (-4.0, 4.0),
    fixed_axis: Literal["kx", "ky", "kz"] = "kz",
    fixed_value: float = 0.0,
    gamma_centered: bool = False,
    bz: bool = False,
    grid: tuple[int, int] = (61, 61),
    fermi_velocity: bool = False,
    grid3d: tuple[int, int, int] = (31, 31, 31),
    refine: tuple[int, int, int] = (0, 0, 0),
    shell_window: float | None = None,
    elev: float = 30.0,
    azim: float = -60.0,
    bxsf_path: str | Path | None = None,
    out_fs_path: str | Path | None = None,
    all_bands: bool = False,
    no_plot: bool = False,
    tr_symm: bool | None = None,
    use_sym: bool = True,
    smearing: float = 0.05,
    eta: float = 0.0,
    energy_window: float | None = None,
    y_limits: tuple[float, float] | None = None,
    qgrid: tuple[int, int] = (51, 51),
    vmax: float | None = None,
    weighting: str = "gaussian",
    wf: Sequence[int] | None = None,
    colormap: str = "viridis",
    color_limits: tuple[float, float] | None = None,
    savefig: str | Path | None = None,
    repo_root: str | Path | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Generate and write ``script.py`` (or ``script_N.py``) to ``directory``."""
    out_path, used_seq = resolve_script_output_path(directory, logger=logger)
    content = render_workflow_script(
        command,
        wout=wout,
        hr_path=hr_path,
        input_bxsf_path=input_bxsf_path,
        input_fs_path=input_fs_path,
        fermi_input=fermi_input,
        fermi_energy=fermi_energy,
        fermi_energy_known=fermi_energy_known,
        strict=strict,
        spinors=spinors,
        spin_order=spin_order,
        divide_by_degeneracy=divide_by_degeneracy,
        verbosity=verbosity,
        kpath=kpath,
        num_ticks=num_ticks,
        energy_limits=energy_limits,
        fixed_axis=fixed_axis,
        fixed_value=fixed_value,
        gamma_centered=gamma_centered,
        bz=bz,
        grid=grid,
        fermi_velocity=fermi_velocity,
        grid3d=grid3d,
        refine=refine,
        shell_window=shell_window,
        elev=elev,
        azim=azim,
        bxsf_path=bxsf_path,
        out_fs_path=out_fs_path,
        all_bands=all_bands,
        no_plot=no_plot,
        tr_symm=tr_symm,
        use_sym=use_sym,
        smearing=smearing,
        eta=eta,
        energy_window=energy_window,
        y_limits=y_limits,
        qgrid=qgrid,
        vmax=vmax,
        weighting=weighting,
        wf=wf,
        colormap=colormap,
        color_limits=color_limits,
        savefig=savefig,
        repo_root=repo_root,
    )
    out_path.write_text(content, encoding="utf-8")
    if logger is not None and not used_seq:
        logger.info("Wrote auto-generated Python script to %s", out_path)
    return out_path
