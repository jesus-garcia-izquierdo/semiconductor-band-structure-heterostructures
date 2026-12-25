"""01. Ocupación de los estados y densidad de estados de un gas de electrones libres (teoría: parte 2).

    fermi   cómo se ensancha el escalón de ocupación con la temperatura
    dos     por qué la dimensión cambia el número de estados cerca del borde de la banda: g ~ E^(d/2 - 1)

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandlab.carriers import fermi
from bandlab.plotting import ELECTRON, FERMI, LANGUAGES, Labels, figure, save


def draw_fermi(t):
    fig, ax = figure(44)
    energy = np.linspace(-120, 120, 800)                              # meV desde el nivel de Fermi
    for temperature, colour in ((4.2, "#0F2F7A"), (77, "#4A78DE"), (300, "#93B0F0")):
        ax.plot(energy, fermi(energy * 1e-3, temperature), color=colour)
    for x, y, value, fmt in ((3, .93, 4.2, ".1f"), (11, .27, 77, ".0f"), (52, .2, 300, ".0f")):
        ax.text(x, y, t.number(value, fmt) + " K", fontsize=6.5)
    ax.axvline(0, color=FERMI, lw=.8, ls="--")
    ax.text(-3, .03, t("nivel de Fermi", "Fermi level"), ha="right", fontsize=6.5)
    ax.set(xlabel=r"$E-E_F$ (meV)", ylabel=t(r"ocupación media $f$", r"mean occupation $f$"), ylim=(0, 1.08), xlim=(-120, 120))
    save(fig, "fermi", t.language)


def draw_dos(t):
    fig, axes = figure(40, 1, 3)
    energy = np.linspace(1e-3, 1, 600)
    # El número de estados en una esfera de radio k ~ sqrt(E) en d dimensiones es N ~ E^(d/2); g es su derivada.
    shapes = (.25 / np.sqrt(energy), np.full_like(energy, .5), np.sqrt(energy))
    for ax, g, title in zip(axes, shapes, ("1D", "2D", "3D")):
        e, g = np.r_[0, energy], np.r_[0, g]
        filled = e <= .6
        ax.fill_between(e[filled], g[filled], color=ELECTRON, alpha=.18, lw=0)
        ax.plot(e, g, color=ELECTRON)
        ax.axvline(.6, color=FERMI, lw=.8, ls="--")
        ax.set(title=title, ylim=(0, 1.05), xlim=(-.05, 1), xticks=[0, .6], yticks=[])
        ax.set_xticklabels([r"$E_0$", r"$E_F$"])
    axes[0].set_ylabel(r"$g(E)$")
    axes[1].set_xlabel(t("energía", "energy"))
    save(fig, "dos", t.language)


def main():
    for language in LANGUAGES:
        t = Labels(language)
        draw_fermi(t)
        draw_dos(t)


if __name__ == "__main__":
    main()
