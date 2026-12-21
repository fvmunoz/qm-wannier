# qm-wannier

## Project Scope
Lightweight Python tools for Wannier90 post-processing and electronic-structure diagnostics:
- Parsing `seedname.wout`, `seedname.win`, and `seedname_hr.dat`
- Fermi-level resolution (from `.win` / `OUTCAR` or explicit CLI override)
- Band dispersion, Wannier-projected weights, Fermi-surface / `.bxsf` utilities
- Nesting functions and bare Lindhard susceptibility $\chi(\mathbf{q})$ from real-space tight-binding Hamiltonians

## Conventions
- Prefer direct NumPy/SciPy implementations over fragile third-party wrappers.
- Keep parsers defensive with optional diagnostic verbosity (`-q`, `-v`, `-vv`) and explicit unit documentation (eV, Å, Ha).
- Every CLI entry point must use `argparse` and return clean exit codes.
- Write unit tests under `tests/` using synthetic tight-binding fixtures (no large DFT binaries in git).
