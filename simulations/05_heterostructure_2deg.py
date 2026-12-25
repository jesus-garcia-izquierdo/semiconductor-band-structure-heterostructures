"""05. Heteroestructura AlGaAs/GaAs con dopaje modulado, autoconsistente a 4.2 K (teoría: parte 6).

    r_bandas   diagrama de bandas      r_carga   carga y campo
    r_pozo     estados confinados      r_sub     sub-bandas en el plano y densidad de estados en 2D
    r_conv     convergencia del ciclo de Schrödinger-Poisson

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandlab.confinement import airy_levels
from bandlab.constants import EPS_0, H2M, Q_E
from bandlab.heterostructure import SchrodingerPoisson, conduction_offset, reference_structure
from bandlab.plotting import ELECTRON, FERMI, FIELD, GREY, HOLE, ION, LANGUAGES, LIGHT, Labels, figure, record, save

MASS, STEP = 0.067, 0.125
SHEET = EPS_0 * 1e9 / Q_E * 1e-4                                      # eps_r F (V/nm) -> electrones por cm^2 (Gauss)


def analyse(s):
    """Números que se citan en los documentos, con comprobaciones independientes de la solución."""
    x = s.zq - s.z_interface
    def at(d): return np.argmin(np.abs(s.z - s.z_interface - d))      # nodo a una distancia d de la intercara
    spacer, deep, edge = at(-13), at(120), at(0)
    k_f = np.sqrt(2 * np.pi * s.n_s * 1e-14)
    # El campo que siente en promedio un electrón del gas es la media de los campos a ambos lados.
    mean_field = (s.field[spacer] * s.eps[spacer] / 12.9 + s.field[deep]) / 2
    bottom = s.ec[edge] - conduction_offset(.3) / 2                   # el nodo de la intercara guarda la media de los dos lados
    half = .5 * STEP * s.psi2[0][np.abs(x) < 1e-6].sum()
    record("reference_structure", dict(
        n_s=s.n_s, levels_meV=list(s.levels[:4] * 1e3), k_F=k_f, lambda_F=2 * np.pi / k_f,
        mean_distance_nm=(s.psi2[0] * x).sum() * STEP, barrier_probability=s.psi2[0][x < -1e-6].sum() * STEP + half,
        well_bottom_meV=bottom * 1e3, E0_above_bottom_meV=(s.levels[0] - bottom) * 1e3, E1_above_bottom_meV=(s.levels[1] - bottom) * 1e3,
        airy_meV=list(airy_levels(mean_field, MASS, 2) * 1e3), mean_field_kV_cm=mean_field * 1e4,
        gauss_over_n_s=(s.eps[spacer] * s.field[spacer] - s.eps[deep] * s.field[deep]) * SHEET / s.n_s,
        donors=s.donors_ionised.sum() * STEP * 1e-7, surface=-SHEET * s.eps[1] * s.field[1], substrate=SHEET * 12.9 * s.field[-2],
        doped_layer_minimum_meV=s.ec[(s.z > 10.5) & (s.z < 39.5)].min() * 1e3, history_V=s.history,
        mesh={str(h): SchrodingerPoisson(reference_structure(), step=h).solve().n_s for h in (.5, .25, STEP)}))


def draw_bands(t, s):
    fig, ax = figure(62)
    ax.axvspan(10, 40, color=ION, alpha=.08, lw=0)
    ax.axvspan(40, 60, color=LIGHT, alpha=.6, lw=0)
    ax.plot(s.z, s.ec, color=ELECTRON)
    ax.plot(s.z, s.ev, color=HOLE)
    ax.axhline(0, color=FERMI, lw=.9, ls="--")
    for y, name in ((.2, "$E_C$"), (-.2, "$E_F$"), (-1.33, "$E_V$")):
        ax.text(158, y, name, ha="right")
    for x, name in ((25, "AlGaAs:Si"), (50, t("espac.", "spacer")), (110, "GaAs")):
        ax.text(x, .84, name, ha="center", fontsize=6.3)
    ax.set(xlim=(0, 160), ylim=(-2, .95), xlabel=t(r"profundidad $z$ (nm)", r"depth $z$ (nm)"), ylabel=t("energía (eV)", "energy (eV)"))
    save(fig, "r_bandas", t.language)


def draw_well(t, s):
    fig, ax = figure(60)
    x = s.zq - s.z_interface
    ax.plot(s.z - s.z_interface, s.ec * 1e3, color=FIELD)
    ax.axhline(0, color=FERMI, lw=.9, ls="--")
    for j in range(2):
        level, y = s.levels[j] * 1e3, s.psi2[j] * 330
        seen = y > .4
        ax.fill_between(x, level, level + y, where=seen, color=ELECTRON, alpha=.25, lw=0)
        ax.plot(np.where(seen, x, np.nan), level + y, color=ELECTRON, lw=1)
        ax.plot([0, 45], [level] * 2, color=ELECTRON, lw=.6)
        ax.text(44.5, level + (6 if j else -7), fr"$E_{j}$", ha="right", va="center")
    ax.text(-14, 5, r"$E_F$"); ax.text(28, 47, r"$E_C(z)$")
    ax.set(xlim=(-15, 45), ylim=(-70, 80), xlabel=t("distancia a la intercara (nm)", "distance to the interface (nm)"),
           ylabel=t("energía (meV)", "energy (meV)"))
    save(fig, "r_pozo", t.language)


def draw_charge(t, s):
    fig, (a, b) = figure(76, 2, 1, sharex=True)
    for density, colour in ((s.donors_ionised / 1e18, ION), (-s.n / 1e18, ELECTRON)):
        a.fill_between(s.z, density, color=colour, alpha=.35, lw=0)
        a.plot(s.z, density, color=colour, lw=1)
    a.axhline(0, color=GREY, lw=.6)
    a.text(25, .45, t("donadores\nionizados", "ionised\ndonors"), ha="center", va="center", fontsize=6.5)
    a.text(84, -.33, t("electrones", "electrons"))
    a.set(ylabel=r"$\rho/e$ (10$^{18}$ cm$^{-3}$)", ylim=(-.55, 1.1))
    b.plot(s.z, s.field * 1e4, color=FIELD)
    b.axhline(0, color=GREY, lw=.6)
    b.set(xlim=(0, 120), ylabel=r"$F_z$ (kV/cm)", xlabel=t(r"profundidad $z$ (nm)", r"depth $z$ (nm)"))
    save(fig, "r_carga", t.language)


def draw_convergence(t, s):
    fig, ax = figure(40)
    steps = range(1, len(s.history) + 1)
    ax.semilogy(steps, np.array(s.history) * 1e3, "o-", color=FIELD, ms=4)
    ax.set(xlabel=t("iteración", "iteration"), ylabel=t(r"cambio de $\phi$ (mV)", r"change of $\phi$ (mV)"), xticks=steps)
    save(fig, "r_conv", t.language)


def draw_subbands(t, s):
    fig, (a, b) = figure(56, 1, 2, sharey=True, width_ratios=(1.4, 1))
    k, levels = np.linspace(-.35, .35, 400), s.levels * 1e3
    for j in range(3):
        energy = levels[j] + H2M / MASS * k**2 * 1e3                  # movimiento libre en el plano
        a.plot(k, energy, color=ELECTRON, lw=1)
        a.plot(k, np.where(energy < 0, energy, np.nan), color=ELECTRON, lw=3)
        a.text(0, levels[j] + 2, fr"$E_{j}$", ha="center")
    a.set(xlim=(-.35, .35), ylim=(-20, 60), xlabel=r"$k_\parallel$ (nm$^{-1}$)", ylabel=r"$E-E_F$ (meV)")
    energy = np.linspace(-20, 60, 2000)
    steps = (energy[:, None] > levels).sum(1)                         # un escalón por cada nivel ya superado
    b.plot(steps, energy, color=ELECTRON)
    b.fill_betweenx(energy, steps, where=energy < 0, color=ELECTRON, alpha=.3, lw=0)
    b.set(xlabel=r"$g/g_{2D}$", xlim=(0, 4.4), xticks=[0, 1, 2, 3, 4])
    for ax in (a, b):
        ax.axhline(0, color=FERMI, lw=.9, ls="--")
    save(fig, "r_sub", t.language)


def main():
    s = SchrodingerPoisson(reference_structure(), step=STEP).solve()
    analyse(s)
    for language in LANGUAGES:
        t = Labels(language)
        for draw in (draw_bands, draw_well, draw_charge, draw_convergence, draw_subbands):
            draw(t, s)


if __name__ == "__main__":
    main()
