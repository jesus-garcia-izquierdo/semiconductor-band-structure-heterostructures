"""Pruebas físicas: cada una compara el código con un resultado exacto o con una ley de conservación.

Se ejecutan con `python tests/test_physics.py` o con `pytest`.

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandlab.carriers import dos_2d, effective_dos, fermi_half, intrinsic_density, solve_neutrality
from bandlab.confinement import airy_levels, eigenstates, fang_howard_level
from bandlab.constants import EPS_0, H2M, K_B, Q_E
from bandlab.heterostructure import SchrodingerPoisson, reference_structure
from bandlab.periodic import kronig_penney_trace, plane_wave_bands


def test_fermi_integral_limits():
    """Límite de Boltzmann e^eta y límite degenerado (4/3 sqrt(pi)) eta^(3/2) (1 + pi^2/8 eta^2)."""
    assert np.isclose(fermi_half(-15)[0], np.exp(-15), rtol=1e-5)
    assert np.isclose(fermi_half(40)[0], 4 / (3 * np.sqrt(np.pi)) * 40**1.5 * (1 + np.pi**2 / (8 * 40**2)), rtol=1e-4)


def test_gap_of_weak_potential():
    """El primer gap es 2|U_G| a primer orden."""
    bands = plane_wave_bands(np.array([np.pi / .4]), .4, .05)
    assert np.isclose(bands[0, 1] - bands[0, 0], .1, rtol=1e-3)


def test_kronig_penney_without_barriers():
    """Con V0 = 0 la condición pasa a ser cos(k d) = cos(q d), la del electrón libre."""
    energy = np.linspace(.01, .5, 50)
    assert np.allclose(kronig_penney_trace(energy, 0, 5, 2, .067), np.cos(np.sqrt(.067 * energy / H2M) * 7))


def test_law_of_mass_action():
    """n p = n_i^2 se cumple también en un cristal dopado."""
    gap = 1.12
    ef, n = solve_neutrality(300, 1e16, .045, gap, 1.08, .81)
    p = effective_dos(.81, 300) * np.exp(-ef / (K_B * 300))
    assert np.isclose(n * p, intrinsic_density(gap, 1.08, .81, 300) ** 2, rtol=1e-3)


def test_triangular_well():
    """Diferencias finitas frente a los ceros de Airy; la energía variacional debe quedar por encima de la exacta."""
    z = np.arange(1, 1201) * .1
    levels, _ = eigenstates(z, 5e-3 * z, np.full(z.size, .067), 3)
    exact = airy_levels(5e-3, .067, 3)
    assert np.allclose(levels, exact, rtol=1e-4)
    assert exact[0] < fang_howard_level(5e-3, .067) < 1.07 * exact[0]


def test_heterostructure_conservation_laws():
    """Ley de Gauss a través del gas, neutralidad global y n_s = g_2D (E_F - E_0)."""
    s = SchrodingerPoisson(reference_structure()).solve()
    sheet = EPS_0 * 1e9 / Q_E * 1e-4
    displacement = s.eps * s.field * sheet
    a, b = (np.argmin(np.abs(s.z - s.z_interface - d)) for d in (-13, 120))
    assert np.isclose(displacement[a] - displacement[b], s.n_s, rtol=1e-4)
    donors = s.donors_ionised.sum() * .25e-7
    assert np.isclose(donors, s.n_s - displacement[1] + displacement[-2], rtol=1e-3)
    assert np.isclose(s.n_s, dos_2d(.067) * -s.levels[0], rtol=1e-6)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("CORRECTA", name)
