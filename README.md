# qm-wannier

Lightweight Python tools for Wannier90 post-processing, tight-binding electronic-structure diagnostics, band structures, and 2D Fermi-surface visualization.

## Features

- **Defensive Wannier90 & VASP I/O (`qm_wannier.io`)**
  - `WoutParser` / `read_wout`: two-stage regex parser (trigger + strict extraction) with loose/strict modes, automatic Bohr $\to$ Å conversion, and smart `.wout` discovery in `./` (validates physical consistency across multiple `.wout` files, raising `WoutConflictError` on different crystals or warning and selecting the newer file on non-critical differences).
  - `read_hr_dat`: fast NumPy-vectorized loader for `seedname_hr.dat` with Wigner-Seitz degeneracy division, `(m, n)` ordering invariance, and Hermiticity diagnostics.
  - `WinParser` and `VaspParser`: Fermi-level extraction from Wannier90 `seedname.win` and VASP `OUTCAR` files.
- **Electronic Band Structures (`qm_wannier.bands`)**
  - Automatic high-symmetry k-point resolution via `seekpath` transformed back into Wannier90's original reciprocal lattice (supports Gamma aliases `G`, `GM`, `Gamma`, `$\Gamma$`, `\Gamma`, `Γ` and automatic `_` retry for labels like `Y2` $\to$ `Y_2`).
  - Vectorized BLAS/LAPACK chunked Fourier interpolation and Hermitian diagonalization (`eigvalsh` / `eigh`).
  - Plain (`simplePlot`) and Wannier-projected color-weighted (`weightedPlot`) band plots.
- **2D Fermi Surfaces (`qm_wannier.fermi2d`)**
  - Planar Fermi-surface cross-sections fixing `--kx`, `--ky`, or `--kz` (default: `kz = 0`).
  - Rectangular fractional grids (`[0, 1] x [0, 1]` or `--gamma` for `[-0.5, 0.5] x [-0.5, 0.5]`) or exact 2D slices clipped to the 3D 1st Brillouin zone polygon (`--bz`, in $\text{\AA}^{-1}$).
  - Three plotting modes: plain (`simplePlot`), Wannier orbital weight (`--wf`, `weightedPlot`), and exact analytic Hellmann-Feynman energy gradient magnitude $|\nabla_{\mathbf{k}} E|$ (`--velocity` / `--fermi-velocity`, `velocityPlot`, exact for non-orthogonal lattices).
  - Automatic orthogonality check on the held-constant reciprocal vector (logs real & reciprocal lattices at `INFO` if orthogonal, `WARNING` if non-orthogonal).

---

## Requirements & Installation

- Python $\ge 3.10$
- Dependencies: `numpy`, `scipy`, `seekpath`, `matplotlib`

Install in editable mode inside your Python/conda environment:

```bash
pip install -e .
```

You can also run the standalone executable directly from the repository without installing (it automatically resolves `src/`):

```bash
./bin/qm-wannier --help
```

Optionally add `bin/` to your `PATH` so `qm-wannier` can be invoked from any calculation directory.

---

## Units & Conventions

| Quantity | Canonical Unit |
| --- | --- |
| Lengths, lattice vectors, atomic Cartesian coords, Wannier centres | **Å** (Bohr converted automatically via `0.529177210903 Å/Bohr`) |
| Reciprocal-space vectors & k-path distances ($2\pi$ convention) | **$\text{\AA}^{-1}$** |
| Wannier spreads ($\Omega_I, \Omega_D, \Omega_{OD}, \Omega_{\text{Total}}$) | **$\text{\AA}^2$** |
| Unit-cell volume | **$\text{\AA}^3$** |
| Energies, hoppings, Fermi level | **eV** |
| Energy gradient magnitude $|\nabla_{\mathbf{k}} E|$ (`--velocity`) | **$\text{eV}\cdot\text{\AA}$** |
| Wannier function indices (`--wf`) | **1-based** on the CLI (1-based $\to$ 0-based Python mapping is printed unless `-q` is set) |

- **Degeneracy weights (`read_hr_dat`)**: hoppings are divided by Wigner-Seitz degeneracies $g(\mathbf{R})$ on load by default so $H(\mathbf{k}) = \sum_{\mathbf{R}} \text{hoppings}[\mathbf{R}]\, e^{i 2\pi \mathbf{k}\cdot\mathbf{R}}$. Pass `--no-degeneracy-division` (or `divide_by_degeneracy=False`) to retain raw $H(\mathbf{R})$; raw values are also accessible via `hr.raw_hoppings`.
- **Verbosity flags**:
  - `-q` / `--quiet`: `ERROR` only (also suppresses the `--wf` 1-based $\to$ 0-based printout)
  - default: `WARNING`
  - `-v`: `INFO` (prints parsed atoms, SeeK-path resolved k-point coordinates, orthogonal lattice info, timing summaries)
  - `-vv`: `DEBUG` (detailed Stage-1/Stage-2 regex traces)

---

## CLI Usage

### 1. Inspect a `.wout` file

```bash
# Smart-search './' for *.wout
qm-wannier -v

# Explicit .wout file or directory (strict fails on Stage-1/Stage-2 mismatches)
qm-wannier --wout path/to/wannier90.wout --strict -v
```

### 2. Electronic Band Structure (`bands`)

```bash
# Plain band structure along a SeeK-path high-symmetry path (Fermi level from OUTCAR)
qm-wannier bands \
  --hr wannier90_hr.dat \
  --kpath 'G-Z-D-B-G' 'A-E-Z' \
  -f OUTCAR \
  --elim -4 4 \
  --nticks 50 \
  -v

# Wannier-projected color-weighted bands (1-based WF indices; accepts spaces, commas, or ranges)
qm-wannier bands \
  --hr wannier90_hr.dat \
  --kpath G-Y2-C2-Z \
  -f wannier90.win \
  --wf 1-6 12 \
  --cmap plasma \
  --clim 0 0.8 \
  --savefig bands_weighted.png
```

Key `bands` options:
- `--hr FILE` / `--band-dat FILE` (mutually exclusive; `--band-dat` parser is currently a stub raising `NotImplementedError`)
- `-k, --kpath SEG [...]`: high-symmetry path segments separated by `-`, disconnected segments separated by spaces (required with `--hr`, forbidden with `--band-dat`)
- `-e, --elim, --energy-limits EMIN EMAX`: energy window in eV (default: `-4 4`)
- `--nticks, --num-ticks N`: k-point subdivisions on the reference leg (default: `50`)
- `-f, --fermi, --fermi-energy EF_OR_FILE`: float in eV, `.win` file, or VASP `OUT*` file (falls back to `.wout`, else warns and uses `0.0` eV)
- `--wf IDX [...]`, `--cmap, --colormap NAME`, `--clim CMIN CMAX`, `--savefig FILE`

### 3. 2D Fermi Surface (`fermi2D`)

```bash
# Default kz = 0 slice on [0, 1] x [0, 1]
qm-wannier fermi2D --hr wannier90_hr.dat -f wannier90.win

# Gamma-centered [-0.5, 0.5] x [-0.5, 0.5] slice at kx = 0.2
qm-wannier fermi2D --hr wannier90_hr.dat --kx 0.2 --gamma -f OUTCAR

# Exact 1st Brillouin zone slice at ky = 0 colored by Wannier orbital weight
qm-wannier fermi2D \
  --hr wannier90_hr.dat \
  --ky 0 \
  --bz \
  -f OUTCAR \
  --wf 1-6 \
  --cmap plasma \
  --clim 0 0.8 \
  --nk 81 \
  --savefig fermi_ky0_wf.pdf

# Exact 1st Brillouin zone slice colored by Fermi velocity gradient |grad_k E| (eV*Ang)
qm-wannier fermi2D \
  --hr wannier90_hr.dat \
  --ky 0 \
  --bz \
  --velocity \
  -f OUTCAR \
  --cmap inferno \
  --savefig fermi_ky0_vel.png
```

Key `fermi2D` options:
- `--hr FILE`: Wannier90 `seedname_hr.dat` (required)
- `--kx FLOAT` / `--ky FLOAT` / `--kz FLOAT`: mutually exclusive fixed fractional coordinate (default: `--kz 0.0`)
- `--gamma`: center rectangular plot around $\Gamma$ (`[-0.5, 0.5]^2` instead of `[0, 1]^2`)
- `--bz`: clip to the exact 2D cross-section of the 1st Brillouin zone in $\text{\AA}^{-1}$
- `--nk, --grid N [NY]`: 2D mesh resolution (default: `61 x 61`)
- `--wf IDX [...]` / `--velocity, --fermi-velocity`: mutually exclusive coloring modes (omit both for `simplePlot`)
- `-f, --fermi, --fermi-energy EF_OR_FILE`, `--cmap, --colormap NAME`, `--clim CMIN CMAX`, `--savefig FILE`

---

## Python API Quickstart

```python
from qm_wannier import (
    read_wout,
    read_hr_dat,
    WinParser,
    VaspParser,
    diagonalize_hr_kpoints,
    compute_hr_bands_and_velocity,
)
import numpy as np

wout = read_wout("wannier90.wout")          # or read_wout() to smart-search './'
hr = read_hr_dat("wannier90_hr.dat")        # hoppings divided by g(R) by default
ef = VaspParser().read_fermi_energy("OUTCAR")

k_pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
evals = diagonalize_hr_kpoints(hr, k_pts)   # shape (2, num_wann), in eV
evals, grad_mag = compute_hr_bands_and_velocity(hr, k_pts, wout.lattice_vectors)
```

---

## Project Layout

```text
qm-wannier/
├── bin/
│   └── qm-wannier          # Standalone executable CLI entry point
├── src/qm_wannier/
│   ├── __init__.py         # Lazy public API exports
│   ├── io.py               # WoutParser, WinParser, VaspParser, read_hr_dat, logging helpers
│   ├── bands.py            # SeeK-path resolution, vectorized band diagonalization & plotting
│   └── fermi2d.py          # 2D Fermi surfaces, BZ polygon clipping, Hellmann-Feynman |grad_k E|
├── tests/                  # Test data / unit tests
├── pyproject.toml
└── README.md
```
