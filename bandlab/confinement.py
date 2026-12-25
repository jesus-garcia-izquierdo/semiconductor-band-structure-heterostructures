"""Estados de un electrón en un potencial suave (ecuación de la función envolvente).

La red ya está contenida en la masa efectiva y en el borde de la banda. Solo queda resolver la ecuación
de Schrödinger de una partícula en el potencial E_C(z).

Autor: Jesús García Izquierdo
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import ai_zeros

from .constants import H2M


def eigenstates(z, potential, mass, count=8):
    """Primeras soluciones de -(hbar^2/2) d/dz[(1/m) dpsi/dz] + V psi = E psi (BenDaniel-Duke).

    z en nm (malla uniforme), potencial en eV y masa en unidades de m_e, dados en cada nodo.
    Al aproximar las derivadas por diferencias, cada nodo solo se relaciona con sus dos vecinos y la matriz
    es tridiagonal. Tomamos la masa en el punto medio entre nodos: así la matriz es simétrica, las energías
    son reales y la corriente de probabilidad es continua donde cambia el material.

    Devuelve las energías (array 1D) y las funciones de onda psi[j, i] (una fila por nivel), normalizadas a 1.
    """
    h = z[1] - z[0]
    hop = H2M / h**2 / (0.5 * (mass[1:] + mass[:-1]))
    diagonal = potential + np.r_[hop[0], hop] + np.r_[hop, hop[-1]]
    energy, psi = eigh_tridiagonal(diagonal, -hop, select="i", select_range=(0, count - 1))
    return energy, psi.T / np.sqrt(h)


def airy_levels(field, mass, count=5):
    """Niveles exactos (eV) del pozo triangular E = field * z con una pared en z = 0 (campo en V/nm).

    Con hbar^2/2m y eF solo puede formarse una longitud, z0 = (hbar^2/2m eF)^(1/3). Medida en z0, la ecuación
    queda sin parámetros, psi'' = x psi, y la condición psi(0) = 0 selecciona los ceros de la función de Airy.
    """
    return -ai_zeros(count)[0] * (H2M / mass) ** (1 / 3) * field ** (2 / 3)


def wkb_levels(field, mass, count=5):
    """Niveles semiclásicos: int k dz = (j + 3/4) pi, con una pared y un punto de retroceso suave."""
    j = np.arange(count)
    return (H2M / mass) ** (1 / 3) * (1.5 * np.pi * (j + 0.75) * field) ** (2 / 3)


def fang_howard_level(field, mass):
    """Estado fundamental variacional con psi ~ z exp(-b z/2): mínimo de hbar^2 b^2/8m + 3 eF/b."""
    b = (6 * field * mass / H2M) ** (1 / 3)                  # condición de mínimo, dE/db = 0
    return H2M / mass * b**2 / 4 + 3 * field / b
