"""03. Electrones y huecos en un semiconductor (teoría: parte 4).

    gf    los portadores son el producto de los estados disponibles y su ocupación
    reg   Si:P entre 17 K y 1000 K: congelación, saturación y régimen intrínseco a partir de la neutralidad

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandlab.carriers import fermi, intrinsic_density, solve_neutrality, varshni
from bandlab.plotting import ELECTRON, FERMI, GREY, HOLE, ION, LANGUAGES, LIGHT, Labels, figure, record, save

SI = dict(m_e=1.08, m_h=.81)                                          # masas de densidad de estados del silicio
def si_gap(temperature): return varshni(1.17, 4.73e-4, 636, temperature)


def draw_product(t):
    """Usamos un gap de 0.4 eV y 600 K para que los portadores se vean en escala lineal."""
    fig, (a, b) = figure(52, 1, 2, sharey=True)
    gap, energy = .4, np.linspace(-.35, .75, 1500)
    mu = gap / 2
    g_c, g_v = np.sqrt(np.maximum(energy - gap, 0)), np.sqrt(np.maximum(-energy, 0))
    f = fermi(energy - mu, 600)
    a.plot(g_c, energy, color=ELECTRON)
    a.plot(g_v, energy, color=HOLE)
    a.plot(f * .62, energy, color=GREY, ls="--", lw=1)
    a.text(.6, mu + .015, r"$E_F$", ha="right")
    a.text(.3, .62, r"$g_c$"); a.text(.3, -.25, r"$g_v$"); a.text(.42, .1, r"$f$", color=GREY)
    a.set(xticks=[], yticks=[0, gap], xlabel=t("estados y ocupación", "states and occupation"), xlim=(0, .64), title=t("estados", "states"))
    a.set_yticklabels([r"$E_V$", r"$E_C$"])
    n, p = g_c * f, g_v * (1 - f)
    for density, colour in ((n, ELECTRON), (p, HOLE)):
        b.fill_betweenx(energy, density / n.max(), color=colour, alpha=.35, lw=0)
        b.plot(density / n.max(), energy, color=colour)
    for ax in (a, b):
        ax.axhspan(0, gap, color=LIGHT, alpha=.6, lw=0)
        ax.axhline(mu, color=FERMI, lw=.8)
    b.text(.45, .53, t("electrones", "electrons")); b.text(.45, -.22, t("huecos", "holes"))
    b.set(xticks=[], xlabel=t("portadores por energía", "carriers per energy"), xlim=(0, 1.15), title=t("producto", "product"))
    save(fig, "gf", t.language)


def regimes(donors=1e16, binding=.045):
    inverse = np.linspace(1, 60, 160)                                 # 1000/T
    temperature = 1000 / inverse
    solution = np.array([solve_neutrality(T, donors, binding, si_gap(T), **SI) for T in temperature])
    n_i = intrinsic_density(si_gap(temperature), SI["m_e"], SI["m_h"], temperature)
    record("silicon", dict(
        n_300K=solve_neutrality(300, donors, binding, si_gap(300), **SI)[1],
        T_intrinsic=np.interp(0, np.log(n_i / donors)[::-1], temperature[::-1]),
        ni_Si=intrinsic_density(si_gap(300), 1.08, .81, 300),
        ni_GaAs=intrinsic_density(varshni(1.519, 5.405e-4, 204, 300), .067, .48, 300),
        ni_AlGaAs=intrinsic_density(varshni(1.519, 5.405e-4, 204, 300) + .3741, .0919, .51, 300)))
    return inverse, solution, si_gap(temperature), n_i, binding


def draw_regimes(t, inverse, solution, gap, n_i, binding):
    fig, (a, b) = figure(84, 2, 1, sharex=True, height_ratios=(1.25, 1))
    a.semilogy(inverse, solution[:, 1], color=ELECTRON)
    a.semilogy(inverse, n_i, color=GREY, ls="--", lw=1)
    a.set(ylim=(1e10, 1e19), ylabel=r"$n$ (cm$^{-3}$)")
    a.text(4.2, 3e17, t("intrínseco", "intrinsic")); a.text(10, 2e16, t("saturación", "saturation"))
    a.text(38, 3e15, t("congelación", "freeze-out")); a.text(5, 1e11, r"$n_i$", color=GREY)
    b.plot(inverse, (solution[:, 0] - gap) * 1e3, color=FERMI)
    b.axhline(-binding * 1e3, color=ION, lw=.8, ls="--")
    b.axhline(0, color=ELECTRON, lw=.8)
    b.plot(inverse, -gap / 2 * 1e3, color=GREY, lw=.8, ls=":")
    b.text(59, 8, r"$E_C$", ha="right"); b.text(59, -100, r"$E_D$", ha="right")
    b.text(59, -535, t("centro del gap", "midgap"), ha="right", fontsize=6.5)
    b.set(xlabel=r"$1000/T$ (K$^{-1}$)", ylabel=r"$E_F-E_C$ (meV)", ylim=(-650, 70), xlim=(1, 60))
    save(fig, "reg", t.language)


def main():
    data = regimes()
    for language in LANGUAGES:
        t = Labels(language)
        draw_product(t)
        draw_regimes(t, *data)


if __name__ == "__main__":
    main()
