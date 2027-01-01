# MBC-Solver-HPC (`mbc-solver-hpc`)

**High-Performance C99/OpenMP & 106-Bit Compensated Real Quadratic Polynomial Factorization**

[![CI Status](https://github.com)](https://github.com)
[![Software DOI](https://zenodo.org)](https://doi.org)
[![Preprint DOI](https://zenodo.org)](https://doi.org)
[![ORCID](https://shields.io)](https://orcid.org)

---

## Overview

**MBC-Solver-HPC** implements **MBC-Annealing v7** (*Regularized Macro-Block Quadratic Annealing*) accelerated by a native **C99 / OpenMP** parallel backend (`src/mbc_core.c`) and **106-bit Error-Free Transformations** (`TwoSum` / `TwoProd`).

Unlike standard eigenvalue-based solvers (`numpy.roots`) that suffer from \(\mathcal{O}(n^3)\) complexity and severe root dispersion on high-multiplicity roots, **MBC-Solver-HPC** operates directly in the real quadratic block space \(\mathbb{R}^{2m}\):

\[P(x) = a_0 \prod_{j=1}^{m} (x^2 + S_j x + P_j)\]

This produces real **Second-Order Sections (SOS)** directly suitable for digital signal processing (IIR filters), control systems, and ill-conditioned polynomial analysis.

---

## Architecture & Key Capabilities

* **Multi-Threaded C99 / OpenMP Core (`src/mbc_core.c`):** Parallelizes residual evaluation, analytical 2× 2 positive semi-definite (PSD) spectral repulsion, and block updates across all CPU cores, with automatic fallback to pure NumPy when `gcc` is unavailable.
* **106-Bit Compensated Arithmetic (EFT):** Uses Dekker/Veltkamp `TwoSum` and `TwoProd` error-free transformations to evaluate quadratic remainders in simulated quadruple precision (`float64 + float64`).
* **\(\mathcal{O}(n \log^2 n)\) Subproduct FFT Tree:** Accelerates simultaneous block evaluation on high-degree polynomials.
* **Newton-Polygon Initialization & Exact Deflation:** Initializes block radii from the lower convex hull of \((k, \ln \vert{}a_k\vert{})\) and locks converged isolated quadratic blocks via exact polynomial division.

---

## Quick Start

```bash
git clone https://github.com
cd mbc-solver-hpc
pip install numpy pytest
pytest -v
```

### Python Usage Example

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from mbc_solver import mbc_solve_hpc

# Factorize P(x) = (x - 1)^4 * (x^2 + 1)
poly = np.convolve(np.poly([1.0, 1.0, 1.0, 1.0]), [1.0, 0.0, 1.0])
blocks, back_err, iters, is_odd, backend = mbc_solve_hpc(poly, tol=1e-13)

print(f"Backend: {backend} | Backward error: {back_err:.2e} ({iters} iterations)")
print("Quadratic blocks [S_j, P_j]:\n", blocks)
```

---

## Reproducible Benchmarks (DSP & Wilkinson Polynomials)

Run the built-in benchmark comparing **MBC-Solver-HPC** against `numpy.roots` on high-multiplicity roots and ill-conditioned polynomials:

```bash
python benchmarks/bench_dsp_sos.py
```

---

## Citation

If you use **MBC-Solver-HPC** in academic research or industrial engineering, please cite:

> Mohamed Ghali, *Factorisation Réelle & Complexe des Polynômes par Blocs Quadratiques Régularisés (MBC-Annealing v7)*, Zenodo Preprint DOI: `10.5281/zenodo.24845839`, 2026.  
> Mohamed Ghali, *mbc-solver (v1.0.0)*, Zenodo Software DOI: `10.5281/zenodo.24827339`, 2026.
