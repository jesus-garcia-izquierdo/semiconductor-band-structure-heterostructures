"""02. Bandas y gaps en un potencial periódico de una dimensión (teoría: parte 3).

    nfe    potencial débil: se abre un gap 2|U_G| donde dos ondas libres tienen la misma energía
    kp     Kronig-Penney: están permitidas las energías con |f(E)| <= 1
    mini   superred: al acercar los pozos un nivel se convierte en una minibanda de anchura ~ exp(-kappa b)

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandlab.constants import H2M
from bandlab.heterostructure import conduction_offset
from bandlab.periodic import kronig_penney_bands, kronig_penney_trace, plane_wave_bands
from bandlab.plotting import ELECTRON, FERMI, FIELD, GREY, LANGUAGES, LIGHT, Labels, figure, record, save

V0, MASS, WELL = conduction_offset(0.3), 0.067, 5.0                   # barreras de Al0.3Ga0.7As y pozos de GaAs (eV, m_e, nm)


def nearly_free():
    period, u_g = .4, .6
    k = np.linspace(-np.pi / period, np.pi / period, 241)
    free, bands = plane_wave_bands(k, period, 0), plane_wave_bands(k, period, u_g)
    record("nearly_free", dict(gap=bands[0, 1] - bands[0, 0], twice_u=2 * u_g, edge=H2M * (np.pi / period) ** 2))
    return k * period / np.pi, free, bands


def draw_nearly_free(t, x, free, bands):
    fig, ax = figure(58)
    low, high = bands[0, 0], bands[0, 1]
    ax.plot(x, free, color=GREY, lw=.8, ls="--")
    ax.plot(x, bands, color=ELECTRON)
    ax.axhspan(low, high, color=LIGHT, alpha=.8, lw=0, zorder=0)
    gap = t.number(high - low, ".2f")
    ax.text(0, (low + high) / 2, t(f"gap de {gap} eV", f"gap of {gap} eV"), ha="center", va="center")
    ax.text(0, 4.5, t("electrón libre", "free electron"), color=GREY, ha="center", fontsize=6.5)
    ax.set(ylim=(-.4, 12), xlim=(-1, 1), xticks=[-1, 0, 1], ylabel=t("energía (eV)", "energy (eV)"),
           xlabel=t(r"vector de onda $k$ (zona de Brillouin)", r"wave vector $k$ (Brillouin zone)"))
    ax.set_xticklabels([r"$-\pi/a$", "0", r"$\pi/a$"])
    save(fig, "nfe", t.language)


def draw_kronig_penney(t, bands, barrier=2.0):
    fig, (a, b) = figure(52, 1, 2, sharey=True, width_ratios=(1.1, 1))
    energy = np.linspace(1e-4, .6, 6000)
    f = kronig_penney_trace(energy, V0, WELL, barrier, MASS)
    allowed = np.abs(f) <= 1
    a.axvspan(-1, 1, color=LIGHT, alpha=.6, lw=0)
    a.plot(f, energy * 1e3, color=GREY, lw=1)
    a.plot(np.where(allowed, f, np.nan), energy * 1e3, color=ELECTRON, lw=2)
    a.axhline(V0 * 1e3, color=FIELD, lw=.8, ls="--")
    a.text(2.9, V0 * 1e3 + 8, r"$V_0$", ha="right")
    a.set(xlim=(-2.2, 3), ylim=(0, 600), xlabel=r"$f(E)$", ylabel=t("energía (meV)", "energy (meV)"), xticks=[-1, 0, 1])
    k = np.where(allowed, np.arccos(np.clip(f, -1, 1)) / np.pi, np.nan)   # despejamos k de cos(k d) = f(E)
    for sign in (1, -1):
        b.plot(sign * k, energy * 1e3, color=ELECTRON)
    b.axhspan(bands[0][1] * 1e3, bands[1][0] * 1e3, color=LIGHT, alpha=.8, lw=0, zorder=0)
    b.text(0, 177, "gap", ha="center")
    b.set(xlabel=r"$k$", xticks=[-1, 0, 1], xlim=(-1, 1))
    b.set_xticklabels([r"$-\pi/d$", "0", r"$\pi/d$"])
    save(fig, "kp", t.language)


def minibands():
    barriers = np.linspace(1, 12, 45)
    edges = np.array([kronig_penney_bands(V0, WELL, b, MASS, .24, 60001)[0] for b in barriers]) * 1e3
    width = edges[:, 1] - edges[:, 0]
    level = edges[-1].mean()                                         # nivel del pozo aislado
    kappa = np.sqrt(MASS * (V0 - level / 1e3) / H2M)                 # decaimiento esperado del solapamiento
    thick = barriers >= 4
    slope, intercept = np.polyfit(barriers[thick], np.log(width[thick]), 1)
    record("minibands", dict(fitted_decay=-slope, kappa=kappa, isolated_level_meV=level,
                             width_2nm=np.interp(2, barriers, width), width_10nm=np.interp(10, barriers, width)))
    return barriers, edges, width, np.exp(intercept + (kappa + slope) * 8 - kappa * barriers)


def draw_minibands(t, barriers, edges, width, law):
    fig, (a, b) = figure(48, 1, 2)
    a.fill_between(barriers, edges[:, 0], edges[:, 1], color=ELECTRON, alpha=.25, lw=0)
    a.plot(barriers, edges, color=ELECTRON, lw=1)
    a.text(11.8, 95, t("nivel del\npozo aislado", "level of an\nisolated well"), ha="right", fontsize=6.5)
    label = t(r"barrera $b$ (nm)", r"barrier $b$ (nm)")
    a.set(xlabel=label, ylabel=t("energía (meV)", "energy (meV)"), xlim=(1, 12), ylim=(0, 200))
    b.semilogy(barriers, width, color=ELECTRON)
    b.semilogy(barriers, law, color=FERMI, ls="--", lw=1)
    b.text(6.6, 14, r"$\propto e^{-\kappa b}$")
    b.set(xlabel=label, ylabel=t("anchura (meV)", "width (meV)"), xlim=(1, 12), yticks=[.1, 1, 10, 100])
    b.set_yticklabels([t.number(.1, ".1f"), "1", "10", "100"])
    save(fig, "mini", t.language)


def main():
    nfe, mini = nearly_free(), minibands()
    bands = kronig_penney_bands(V0, WELL, 2.0, MASS, .6)
    record("kronig_penney_meV", [[1e3 * e for e in band] for band in bands])
    for language in LANGUAGES:
        t = Labels(language)
        draw_nearly_free(t, *nfe)
        draw_kronig_penney(t, bands)
        draw_minibands(t, *mini)


if __name__ == "__main__":
    main()
