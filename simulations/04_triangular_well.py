"""04. Pozo triangular: niveles numéricos comparados con la solución exacta de Airy (teoría: parte 5).

Comprobamos así la resolución de la ecuación de Schrödinger antes de usarla con un potencial autoconsistente.

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandlab.confinement import airy_levels, eigenstates, fang_howard_level, wkb_levels
from bandlab.plotting import ELECTRON, FERMI, FIELD, LANGUAGES, Labels, figure, record, save

FIELD_V_NM, MASS = 5e-3, 0.067                                        # 50 kV/cm en GaAs


def solve():
    z = np.arange(1, 1201) * .1                                       # la pared en z = 0 es el nodo que falta
    levels, psi = eigenstates(z, FIELD_V_NM * z, np.full(z.size, MASS), 4)
    record("triangular_well_meV", dict(numerical=list(levels * 1e3), airy=list(airy_levels(FIELD_V_NM, MASS, 4) * 1e3),
                                       wkb=list(wkb_levels(FIELD_V_NM, MASS, 4) * 1e3),
                                       fang_howard=fang_howard_level(FIELD_V_NM, MASS) * 1e3))
    return z, levels * 1e3, psi**2


def draw(t, z, levels, psi2):
    fig, ax = figure(54)
    ax.plot(np.r_[0, 0, z], np.r_[260, 0, FIELD_V_NM * z * 1e3], color=FIELD)
    for j in range(3):
        ax.axhline(levels[j], color=FERMI, lw=.6)
        curve = levels[j] + psi2[j] * 230                             # |psi|^2 dibujada sobre su nivel
        ax.fill_between(z, levels[j], curve, color=ELECTRON, alpha=.25, lw=0)
        ax.plot(z, curve, color=ELECTRON, lw=1)
        ax.text(47.5, levels[j] + 3, fr"$E_{j}$", ha="right")
    ax.text(35, 205, r"$eFz$")
    ax.set(xlim=(-2, 48), ylim=(0, 230), xlabel=r"$z$ (nm)", ylabel=t("energía (meV)", "energy (meV)"))
    save(fig, "airy", t.language)


def main():
    data = solve()
    for language in LANGUAGES:
        draw(Labels(language), *data)


if __name__ == "__main__":
    main()
