# Semiconductor Band Structure and 2D Electron Gas in AlGaAs/GaAs: Schrödinger-Poisson Simulation in Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Topics](https://img.shields.io/badge/topics-condensed--matter%20%7C%20band--structure%20%7C%202DEG%20%7C%20schrodinger--poisson-blue)](https://github.com/topics/condensed-matter-physics)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures/blob/main/notebooks/quick_start.ipynb)

**Author:** [Jesús García Izquierdo](https://github.com/jesus-garcia-izquierdo) | Physicist and Researcher (M.Sc. student in Condensed Matter Physics).

[Versión en español](README.md)

## The Physical Problem

**Scenario.** A crystalline solid contains of order $10^{23}$ valence electrons, which are the *objects* of study. A *field* acts on them, the electrostatic potential, created partly by the ions of the lattice and partly by impurities, interfaces and applied voltages. The *coupling* is the charge: an electron at a point of potential $\phi$ has energy $-e\phi$. The *observables* are the allowed energies and the electron density. The solid is in equilibrium with contacts that fix its temperature and its Fermi level $E_F$.

**1. From N electrons to one.** The full Hamiltonian cannot be solved, because the wave function depends on all coordinates at once. The ions weigh over ten thousand times more than an electron and are treated as fixed (*adiabatic approximation*). The repulsion between electrons is replaced by that of their mean density (*mean field*). The Hamiltonian then becomes a sum of one-electron terms, and it is enough to solve

$$\left[-\frac{\hbar^2}{2m}\nabla^2+U(\mathbf r)\right]\psi_\alpha=E_\alpha\psi_\alpha .$$

**2. How states are occupied.** Electrons are fermions and each state holds at most one. An empty state has weight 1 and an occupied one has weight $e^{-(E-E_F)/k_BT}$. Its mean occupation is the second weight divided by the sum of both, which is the Fermi-Dirac distribution $f(E)$. If $g(E)$ counts the states at each energy, the electron density is

$$n=\int g(E)\,f(E)\,dE,\qquad f(E)=\frac{1}{e^{(E-E_F)/k_BT}+1}.$$

**3. Which energies a crystal allows.** The potential of the ions is periodic. According to Bloch's theorem, states are grouped in bands separated by gaps, and the number of electrons per cell determines whether the solid is a metal, an insulator or a semiconductor. Near a band edge the energy is a parabola, and the electron behaves as if it were free with an effective mass $m^*$.

**4. How bands bend.** A smooth potential $\phi(z)$ shifts the edge of the conduction band, $E_C(z)=E_C^0(z)-e\phi(z)$. Differentiating twice and using the Poisson equation gives $d^2E_C/dz^2=e\rho/\varepsilon$: the curvature of the band indicates the charge at each point.

**5. The particular case.** In a modulation-doped AlGaAs/GaAs heterojunction the donors are only in the AlGaAs. Their electrons move to the GaAs, where the energy is lower, and the field of the ions left behind holds them next to the interface. The perpendicular motion is quantised in levels $E_j$ and the motion in the plane remains free,

$$E=E_j+\frac{\hbar^2k_\parallel^2}{2m^*}.$$

This is a **two-dimensional electron gas (2DEG)**, the system on which HEMT transistors are based and in which the fractional quantum Hall effect was discovered. The electrons create part of the potential that confines them, so the Schrödinger and Poisson equations are solved together, repeating the calculation until the potential stops changing.

## Models and Results

| Script | Physical concept | Result |
|---|---|---|
| [`01_fermi_dirac_and_dos.py`](simulations/01_fermi_dirac_and_dos.py) | Fermi-Dirac distribution and density of states in 1D, 2D and 3D | Transition of width $4k_BT$; constant density of states in 2D |
| [`02_bands_and_gaps.py`](simulations/02_bands_and_gaps.py) | Nearly free electron, Kronig-Penney and tight binding | Gap of 1.20 eV, equal to $2\lvert U_G\rvert$; miniband width $\propto e^{-\kappa b}$, with 0.533 nm⁻¹ against 0.532 in theory |
| [`03_semiconductor_carriers.py`](simulations/03_semiconductor_carriers.py) | Electrons, holes, doping and neutrality | Freeze-out, saturation and intrinsic regime in Si:P |
| [`04_triangular_well.py`](simulations/04_triangular_well.py) | Triangular well compared with the exact Airy solution | First levels at 56.6, 99.0 and 133.7 meV, with error below 0.01 % |
| [`05_heterostructure_2deg.py`](simulations/05_heterostructure_2deg.py) | Self-consistent band diagram at 4.2 K | $n_s=3.63\times10^{11}$ cm⁻², a single occupied sub-band; 12 % of the released electrons reach the gas |
| [`06_gate_and_design.py`](simulations/06_gate_and_design.py) | Gate voltage, thicknesses, aluminium and temperature | Threshold at −0.36 V; saturation at $4.06\times10^{11}$ cm⁻² |
| [`tests/test_physics.py`](tests/test_physics.py) | Exact limits and conservation laws | 6 tests: Gauss, neutrality, mass action, Airy, gap $2\lvert U_G\rvert$ and Fermi integral |

<!-- SPACE FOR GIF/IMAGE: project preview. figures/en/gate_sweep.gif is included; it can be replaced by another capture. -->
<p align="center"><img src="figures/en/gate_sweep.gif" width="640" alt="Band diagram and 2D electron gas as the gate voltage changes"></p>
<p align="center"><em>Conduction band edge and probability density of the electrons as the gate voltage changes. When the level rises above E<sub>F</sub>, the gas disappears.</em></p>

| Band diagram at 4.2 K | Confined states at the interface |
|---|---|
| ![AlGaAs/GaAs band diagram](figures/en/r_bandas.png) | ![Well at the interface](figures/en/r_pozo.png) |

**Limits of the model.** The values depend on the energy fixed at the surface (0.62 eV) and on the assumed depth of the donors (6 meV). Exchange, correlation and DX centres are not included.

## Quick Start

Requirements: Python 3.10 or later, NumPy, SciPy, Matplotlib and Pillow.

```bash
git clone https://github.com/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures.git
cd semiconductor-band-structure-heterostructures
pip install -r requirements.txt
python simulations/05_heterostructure_2deg.py
python run_all.py
python tests/test_physics.py
```

`run_all.py` takes about half a minute. It saves the figures in `figures/` and the numbers in `results/results.json`. The [Google Colab notebook](https://colab.research.google.com/github/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures/blob/main/notebooks/quick_start.ipynb) can be used without installing anything.

## Theory

The theory goes from the general to the particular in six parts: system of N electrons, statistics, periodic potential, semiconductors, heterostructures and results. Every formula is derived or motivated, and each part ends with worked exercises.

- **English:** [Band structure and two-dimensional electron gas (PDF)](documents_english/band_structure_and_2d_electron_gas.pdf)
- **Español:** [Estructura de bandas y gas de electrones bidimensional (PDF)](documents_spanish/estructura_de_bandas_y_gas_2d.pdf)

The LaTeX sources are in the `latex/` folder of each language and are compiled with XeLaTeX.

## How to cite

```bibtex
@software{garcia_izquierdo_band_structure_2026,
  author = {García Izquierdo, Jesús},
  title  = {Semiconductor Band Structure and Modulation-Doped Heterostructures},
  year   = {2026},
  url    = {https://github.com/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures}
}
```
