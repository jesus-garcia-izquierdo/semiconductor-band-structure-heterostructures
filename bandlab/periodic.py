"""Energías que permite un potencial periódico en una dimensión.

TIPOS DE DATOS
    np.ndarray (1D)   vectores de onda k o energías E
    np.ndarray (2D)   bands[i, n]: energía de la banda n en el vector de onda k[i]
    lista de tuplas   (fondo, techo) de cada banda permitida; no sabemos de antemano cuántas habrá

ESTRUCTURA LÓGICA
    plane_wave_bands      potencial débil: diagonalizamos la mezcla de las ondas k + G
    kronig_penney_trace   condición exacta cos(k d) = f(E) para pozos y barreras
    kronig_penney_bands   energías en las que |f(E)| <= 1

Autor: Jesús García Izquierdo
"""
import numpy as np
from scipy.linalg import eigh

from .constants import H2M


def plane_wave_bands(k, period, u_g, waves=9, bands=4):
    """Bandas para U(x) = 2 u_g cos(2 pi x / period).

    El potencial solo contiene G = +-2 pi/period, de modo que acopla cada onda k + G con sus dos vecinas.
    El hamiltoniano es una matriz tridiagonal con las energías del electrón libre en la diagonal.
    """
    m = np.arange(-(waves // 2), waves // 2 + 1)
    coupling = u_g * (np.eye(waves, k=1) + np.eye(waves, k=-1))
    out = np.empty((k.size, bands))
    for i, q in enumerate(k):
        out[i] = eigh(np.diag(H2M * (q + 2 * np.pi * m / period) ** 2) + coupling, eigvals_only=True)[:bands]
    return out


def kronig_penney_trace(energy, height, well, barrier, mass):
    """f(E) en cos(k d) = f(E), para pozos de anchura `well` y barreras (height, barrier).

    q es el número de onda en el pozo. kappa es la constante de decaimiento en la barrera: real por debajo
    de su altura (efecto túnel) e imaginaria por encima. Con números complejos basta una sola fórmula.
    """
    energy = np.asarray(energy, float)
    q = np.sqrt(mass * energy / H2M)
    kappa = np.sqrt((mass * (height - energy) / H2M).astype(complex))
    f = np.cos(q * well) * np.cosh(kappa * barrier) + (kappa**2 - q**2) / (2 * q * kappa) * np.sin(
        q * well) * np.sinh(kappa * barrier)
    return f.real                                            # f es real en los dos casos


def kronig_penney_bands(height, well, barrier, mass, e_max, points=200001):
    """Bandas permitidas [(fondo, techo), ...] en eV: solo existe un k real donde |f(E)| <= 1."""
    energy = np.linspace(1e-6, e_max, points)
    g = np.abs(kronig_penney_trace(energy, height, well, barrier, mass)) - 1
    i = np.where(np.sign(g[1:]) != np.sign(g[:-1]))[0]       # bordes de banda: |f| pasa por 1
    edges = energy[i] - g[i] * (energy[i + 1] - energy[i]) / (g[i + 1] - g[i])
    if g[0] < 0:
        edges = np.r_[energy[0], edges]
    return [(edges[j], edges[j + 1]) for j in range(0, len(edges) - 1, 2)]
