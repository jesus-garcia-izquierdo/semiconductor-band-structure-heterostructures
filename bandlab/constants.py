"""Unidades y constantes universales. Energías en eV, longitudes en nm y densidades en cm^-3 o cm^-2.

Autor: Jesús García Izquierdo
"""
HBAR = 1.054571817e-34        # J s
M_E = 9.1093837015e-31        # kg
Q_E = 1.602176634e-19         # C
K_B = 8.617333262e-5          # eV/K
EPS_0 = 8.8541878128e-12      # F/m

# hbar^2 / 2 m_e en eV nm^2. Con este único número toda energía cinética se escribe E = H2M k^2 / m,
# donde k está en 1/nm y m es la masa efectiva en unidades de la masa del electrón libre.
H2M = HBAR**2 / (2 * M_E) / Q_E * 1e18
