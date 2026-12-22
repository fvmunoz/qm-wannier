"""Band-structure calculation and plotting backbone for ``qm-wannier``.

This module receives already-parsed crystal/Wannier metadata (:class:`WoutData`)
from the CLI entry point, applies band-workflow validation rules, loads
band-specific data files (``seedname_hr.dat`` or ``seedname_band.dat``), and
delegates calculation and plotting to :class:`BandStructureCalculator` and
:class:`BandStructurePlotter`.

All energies (``energy_limits``, ``fermi_energy``) are in **eV**.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn

from qm_wannier.io import HRData, WoutData, configure_logging, read_hr_dat


class BandsError(Exception):
    """Raised on invalid band-structure configuration or workflow inputs."""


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
        - ``energy_limits``: ``(emin, emax)`` in **eV**.
        - ``fermi_energy``: Fermi level in **eV**.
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
    """Stub tight-binding band-structure calculator receiving parsed ``HRData`` and ``WoutData``."""

    def __init__(
        self,
        hr: HRData,
        config: BandPlotConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.hr = hr
        self.wout = wout if wout is not None else config.wout
        self.config = config
        self.logger = configure_logging(config.verbosity, logger=logger)

    def run(self) -> dict[str, object]:
        """Stub entry point printing parsed inputs and calculation options."""
        self.logger.info(
            "BandStructureCalculator stub invoked (num_wann=%d, nrpts=%d, kpath=%s).",
            self.hr.num_wann,
            self.hr.nrpts,
            self.config.kpath_segments,
        )
        summary: dict[str, object] = {
            "source_kind": "hr_dat",
            "hr_source": str(self.hr.source),
            "num_wann": self.hr.num_wann,
            "nrpts": self.hr.nrpts,
            "degeneracy_applied": self.hr.degeneracy_applied,
            "wout_source": str(self.wout.source) if self.wout is not None else None,
            "atoms": len(self.wout.atoms) if self.wout is not None else None,
            "kpath_raw": self.config.kpath_raw,
            "kpath_segments": self.config.kpath_segments,
        }
        print("[bands:calculator stub]")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        return summary


class BandStructurePlotter:
    """Stub band-structure plotter receiving parsed metadata and plotting options."""

    def __init__(
        self,
        config: BandPlotConfig,
        *,
        wout: WoutData | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.wout = wout if wout is not None else config.wout
        self.logger = configure_logging(config.verbosity, logger=logger)

    def plot(self) -> dict[str, object]:
        """Stub entry point printing the plotting options."""
        self.logger.info("BandStructurePlotter stub invoked.")
        summary: dict[str, object] = {
            "energy_limits_eV": self.config.energy_limits,
            "fermi_energy_eV": self.config.fermi_energy,
            "num_ticks": self.config.num_ticks,
            "kpath_segments": self.config.kpath_segments,
            "wout_source": str(self.wout.source) if self.wout is not None else None,
            "verbosity": self.config.verbosity,
        }
        print("[bands:plotter stub]")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        return summary


def run_bands_workflow(
    config: BandPlotConfig,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Apply ``bands`` workflow rules, load band-specific files, and run calculation/plotting.

    Expects ``config.wout`` to have been parsed already by the caller (e.g., ``main``).

    - If ``config.band_dat_path`` is set (with no ``kpath``), dispatches to
      :func:`read_band_dat`, which currently raises :class:`NotImplementedError`.
    - If ``config.hr_path`` is set (with a valid ``kpath``), loads ``_hr.dat``,
      validates ``num_wann`` against ``config.wout`` when present, and invokes
      :class:`BandStructureCalculator` and :class:`BandStructurePlotter`.
    """
    config.validate()
    log = configure_logging(config.verbosity, logger=logger)

    if config.band_dat_path is not None:
        read_band_dat(config.band_dat_path)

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

    calculator = BandStructureCalculator(hr, config, wout=config.wout, logger=log)
    plotter = BandStructurePlotter(config, wout=config.wout, logger=log)
    calculator.run()
    plotter.plot()
