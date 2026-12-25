"""Ocupación de los estados: estadística de Fermi-Dirac aplicada a las bandas de un semiconductor.

Queremos saber cuántos electrones hay en una banda. Para ello hacen falta dos cosas: cuántos estados
hay a cada energía y qué probabilidad tiene cada uno de estar ocupado.

TIPOS DE DATOS
    float        una sola temperatura, un gap o una densidad
    np.ndarray   energías o potenciales en una malla: aplicamos la misma fórmula a todos los puntos a la vez

ESTRUCTURA LÓGICA
    fermi            ocupación de un estado
    fermi_half       integral de (densidad de estados en 3D) x (ocupación)
    effective_dos    N_c: toda la banda sustituida por estados equivalentes situados en su borde
    solve_neutrality nivel de Fermi que hace neutro al cristal

Autor: Jesús García Izquierdo
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from .constants import H2M, HBAR, K_B, M_E, Q_E

_trapezoid = getattr(np, "trapezoid", None) or np.trapz      # NumPy 2 cambió el nombre de esta función


def fermi(energy, temperature):
    """Ocupación media de un estado de energía E medida desde E_F.

    Un estado está vacío (peso 1) o contiene un electrón (peso x = exp(-E/kT)), porque el principio de
    exclusión no permite más. Su ocupación media es x/(1+x). `expit` la calcula sin desbordamientos.
    """
    return expit(-np.asarray(energy, float) / (K_B * temperature))


def fermi_half(eta):
    """Integral de Fermi-Dirac F_1/2(eta) = (2/sqrt(pi)) int_0^inf sqrt(x) / (1 + exp(x - eta)) dx.

    sqrt(x) es la densidad de estados en 3D y eta = (E_F - E_C)/kT. La raíz tiene pendiente infinita en el
    origen, y eso estropea la regla del trapecio. Con el cambio x = s^2 desaparece el problema.
    """
    eta = np.atleast_1d(np.asarray(eta, float))
    upper = np.sqrt(np.maximum(eta, 0) + 40)                 # a partir de aquí el integrando es menor que e^-40
    s = np.linspace(0, 1, 801)[None, :] * upper[:, None]
    return 4 / np.sqrt(np.pi) * _trapezoid(s**2 * expit(eta[:, None] - s**2), s, axis=1)


# La ecuación de Poisson evalúa F_1/2 miles de veces, así que la tabulamos una vez y la interpolamos.
# Interpolamos su logaritmo porque F_1/2 recorre más de 25 órdenes de magnitud.
_ETA = np.linspace(-60, 120, 3601)
_LOG_F = np.log(fermi_half(_ETA))


def fermi_half_fast(eta):
    """F_1/2 interpolada, válida para -60 < eta < 120."""
    return np.exp(np.interp(eta, _ETA, _LOG_F))


def effective_dos(mass, temperature):
    """N_c = 2 (m kT / 2 pi hbar^2)^(3/2) en cm^-3.

    Es lo que queda al integrar la banda parabólica con el peso exp(-(E - E_F)/kT). Todo ocurre como si
    hubiera N_c estados por unidad de volumen situados justo en el borde de la banda.
    """
    return 2 * (mass * M_E * K_B * Q_E * temperature / (2 * np.pi * HBAR**2)) ** 1.5 * 1e-6


def dos_2d(mass):
    """Densidad de estados en 2D, constante: m/(pi hbar^2) en 1/(eV cm^2), con el espín incluido."""
    return mass / (2 * np.pi * H2M) * 1e14


def varshni(gap_0, alpha, beta, temperature):
    """Disminución empírica del gap con la temperatura (ley de Varshni), en eV."""
    return gap_0 - alpha * temperature**2 / (temperature + beta)


def ionised_fraction(level, temperature):
    """Probabilidad de que un donador esté ionizado; `level` es E_D - E_F en eV.

    Hay tres estados posibles: vacío (peso 1), ocupado con espín hacia arriba u ocupado con espín hacia
    abajo (peso exp(-level/kT) cada uno). La repulsión excluye que haya dos electrones. De ahí el factor 2.
    """
    return expit(np.asarray(level, float) / (K_B * temperature) - np.log(2))


def intrinsic_density(gap, m_e, m_h, temperature):
    """n_i = sqrt(N_c N_v) exp(-E_g/2kT), de la ley de acción de masas, en cm^-3."""
    return np.sqrt(effective_dos(m_e, temperature) * effective_dos(m_h, temperature)) * np.exp(
        -gap / (2 * K_B * temperature))


def solve_neutrality(temperature, donors, binding, gap, m_e, m_h):
    """Nivel de Fermi (desde E_V, en eV) y densidad de electrones de un cristal tipo n.

    Al subir E_F, n aumenta y p + N_D^+ disminuye. Por tanto, n - p - N_D^+ = 0 tiene una sola solución,
    que buscamos con el método de Brent en un intervalo algo mayor que el gap.
    """
    kt = K_B * temperature
    n_c, n_v = effective_dos(m_e, temperature), effective_dos(m_h, temperature)

    def net_charge(ef):
        n = n_c * fermi_half((ef - gap) / kt)[0]
        p = n_v * fermi_half(-ef / kt)[0]
        return n - p - donors * ionised_fraction(gap - binding - ef, temperature)

    ef = brentq(net_charge, -0.2, gap + 0.2, xtol=1e-13)
    return ef, n_c * fermi_half((ef - gap) / kt)[0]
