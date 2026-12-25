"""06. Control del gas bidimensional con una puerta y con los parámetros de crecimiento (teoría: parte 6).

    r_puerta   densidad y niveles frente a la tensión de puerta: principio del HEMT
    r_diseno   espaciador, capa dopada, fracción de aluminio y temperatura
    gate_sweep animación del diagrama de bandas al variar la tensión de puerta

Autor: Jesús García Izquierdo
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matplotlib.animation import FuncAnimation, PillowWriter

from bandlab.constants import EPS_0, Q_E
from bandlab.heterostructure import SchrodingerPoisson, reference_structure
from bandlab.plotting import ELECTRON, FERMI, FIELD, GREY, LANGUAGES, Labels, ROOT, figure, plt, record, save

SUPPLY = 3e12                                                         # donadores por cm^2 de la estructura de referencia


def solve(temperature=4.2, gate=0.0, **layers):
    return SchrodingerPoisson(reference_structure(**layers), temperature).solve(gate)


def gate_sweep():
    gate = np.arange(-.44, .2401, .02)
    solutions = [solve(gate=v) for v in gate]
    n_s = np.array([s.n_s for s in solutions])
    neutral = np.array([SUPPLY - s.donors_ionised.sum() * .25e-7 for s in solutions])
    linear = (n_s > .5e11) & (neutral < 1e9)                          # hay gas y todos los donadores están ionizados
    slope, origin = np.polyfit(gate[linear], n_s[linear], 1)

    # Modelo de condensador: dV/dn = e [ sum d_i/eps_i + <z>/eps + 1/(e^2 g_2D) ]. El último término es la
    # capacidad cuántica: con una densidad de estados finita, añadir electrones obliga a subir E_F - E_0.
    distance = np.interp(-.1, gate, [(s.psi2[0] * (s.zq - s.z_interface)).sum() * .25 for s in solutions])
    dos = SchrodingerPoisson(reference_structure()).dos
    quantum = EPS_0 * 12.9 / (Q_E * dos * 1e4) * 1e9                  # expresada como un espesor equivalente de GaAs (nm)
    inverse = (10 / 12.9 + 50 / 12.048 + (distance + quantum) / 12.9) * 1e-9 / EPS_0
    record("gate", dict(slope=slope, threshold_V=-origin / slope, capacitor_slope=1e-4 / inverse / Q_E,
                        mean_distance_nm=distance, quantum_length_nm=quantum, saturation=n_s[-1],
                        saturation_V=gate[np.argmax(neutral > 1e9)]))
    return gate, solutions, n_s, np.polyval((slope, origin), gate)


def draw_gate(t, gate, solutions, n_s, line):
    fig, (a, b) = figure(80, 2, 1, sharex=True)
    a.plot(gate, n_s / 1e11, color=ELECTRON)
    a.plot(gate, np.where(line > 0, line, np.nan) / 1e11, color=GREY, ls="--", lw=.9)
    a.set(ylabel=r"$n_s$ (10$^{11}$ cm$^{-2}$)", ylim=(0, 5.4))
    a.text(.235, 3.35, t("saturación", "saturation"), ha="right")
    a.text(-.17, 2.6, t("condensador", "capacitor"), ha="right")
    levels = np.array([s.levels[:2] for s in solutions]) * 1e3
    b.plot(gate, levels[:, 0], color=ELECTRON)
    b.plot(gate, levels[:, 1], color=ELECTRON, lw=1, alpha=.6)
    b.axhline(0, color=FERMI, lw=.9, ls="--")
    b.text(.1, -11, r"$E_0$"); b.text(.1, 14, r"$E_1$")
    b.set(xlabel=t(r"tensión de puerta $V_g$ (V)", r"gate voltage $V_g$ (V)"), ylabel=r"$E_j-E_F$ (meV)", xlim=(-.44, .24), ylim=(-22, 60))
    save(fig, "r_puerta", t.language)


def design_sweeps():
    spacer, doped = np.arange(0, 41, 4.), np.arange(18, 41, 1.)
    aluminium, temperature = np.arange(.1, .421, .02), np.array([4.2, 20, 40, 77, 120, 160, 200, 250, 300])
    n_spacer = np.array([solve(spacer=v).n_s for v in spacer])
    n_doped = np.array([solve(doped=v).n_s for v in doped])
    n_aluminium = np.array([solve(x=v).n_s for v in aluminium])
    warm = [solve(temperature=v) for v in temperature]
    n_j = np.array([s.n_j for s in warm])
    parallel = [s.n[(s.z > 10) & (s.z < s.z_interface - 15)].sum() * .25e-7 for s in warm]   # electrones que quedan en el AlGaAs
    record("design", dict(spacer=dict(zip(map(str, spacer), n_spacer)), doped=dict(zip(map(str, doped), n_doped)),
                          aluminium=dict(zip(map("{:.2f}".format, aluminium), n_aluminium)),
                          temperature={str(T): dict(n_0=n[0], excited=n[1:].sum(), parallel=p) for T, n, p in zip(temperature, n_j, parallel)}))
    return (spacer, n_spacer), (doped, n_doped), (aluminium, n_aluminium), (temperature, n_j)


def draw_design(t, spacer, doped, aluminium, warm):
    fig, axes = figure(82, 2, 2)
    axes = axes.ravel()
    style = dict(marker="o", ms=2.4, lw=1.2)
    panels = ((spacer, "nm", t("espaciador", "spacer")), (doped, "nm", t("capa dopada", "doped layer")),
              (aluminium, t("fracción $x$", "fraction $x$"), t("aluminio", "aluminium")))
    for ax, ((x, y), label, title) in zip(axes, panels):
        ax.plot(x, y / 1e11, color=ELECTRON, **style)
        ax.set(title=title, xlabel=label, ylim=(0, None))
    temperature, n_j = warm
    ax = axes[3]
    ax.plot(temperature, n_j[:, 0] / 1e11, color=ELECTRON, **style)
    ax.plot(temperature, n_j[:, 1:].sum(1) / 1e11, color=FIELD, **style)
    ax.text(150, n_j[5, 0] / 1e11 + .35, r"$j=0$")
    ax.text(150, n_j[5, 1:].sum() / 1e11 + .45, r"$j\geq1$")
    ax.set(title=t("temperatura", "temperature"), xlabel="K", ylim=(0, None))
    for ax in axes[::2]:
        ax.set_ylabel(r"$n_s$ (10$^{11}$ cm$^{-2}$)")
    save(fig, "r_diseno", t.language)


def animate(t, gate, solutions, n_s):
    """GIF para el README: el pozo se vacía cuando la tensión de puerta se hace negativa."""
    with plt.rc_context({"font.size": 11, "axes.titlesize": 13}):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        x = solutions[0].z - solutions[0].z_interface
        band, = ax.plot(x, solutions[0].ec * 1e3, color=FIELD, lw=2)
        ax.axhline(0, color=FERMI, lw=1.2, ls="--")
        ax.text(43, 4, r"$E_F$"); ax.text(30, 95, r"$E_C(z)$", color=FIELD)
        ax.set(xlim=(-25, 48), ylim=(-90, 200), xlabel=t("distancia a la intercara AlGaAs/GaAs (nm)", "distance to the AlGaAs/GaAs interface (nm)"),
               ylabel=t("energía (meV)", "energy (meV)"))
        fill = []
        order = list(range(len(gate))) + list(range(len(gate) - 2, 0, -1))

        def frame(i):
            s, d = solutions[order[i]], solutions[0].zq - solutions[0].z_interface
            band.set_ydata(s.ec * 1e3)
            while fill:
                fill.pop().remove()
            level, filled = s.levels[0] * 1e3, s.levels[0] < 0
            fill.append(ax.fill_between(d, level, level + s.psi2[0] * 600, where=s.psi2[0] > 1e-3, color=ELECTRON, alpha=.5 if filled else .12, lw=0))
            ax.set_title(rf"$V_g$ = {t.number(gate[order[i]], '+.2f')} V      $n_s$ = {t.number(s.n_s / 1e11, '.2f')} × 10$^{{11}}$ cm$^{{-2}}$")

        folder = ROOT / "figures" / t.language
        FuncAnimation(fig, frame, frames=len(order)).save(folder / "gate_sweep.gif", writer=PillowWriter(fps=12), dpi=100)
        plt.close(fig)


def main():
    gate, solutions, n_s, line = gate_sweep()
    design = design_sweeps()
    for language in LANGUAGES:
        t = Labels(language)
        draw_gate(t, gate, solutions, n_s, line)
        draw_design(t, *design)
        animate(t, gate, solutions, n_s)


if __name__ == "__main__":
    main()
