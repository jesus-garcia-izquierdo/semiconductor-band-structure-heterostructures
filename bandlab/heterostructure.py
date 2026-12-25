"""Solución autoconsistente de Schrödinger-Poisson en una heteroestructura con dopaje modulado.

FÍSICA
    El potencial fija los estados, los estados fijan la carga y la carga fija el potencial. Ninguno se conoce
    de antemano, así que partimos de un potencial de prueba y repetimos el ciclo:

    potencial  ->  E_C(z) = E_C0(z) - phi(z)                      (curvatura de bandas)
    estados    ->  E_j, psi_j(z)                                  (función envolvente)
    ocupación  ->  n(z) = sum_j |psi_j|^2 g_2D kT ln(1 + e^(-E_j/kT)),  E_F = 0
    carga      ->  d/dz(eps dphi/dz) = -e (N_D+ - n)              (Poisson)
    y volvemos al potencial hasta que deja de cambiar.

TIPOS DE DATOS
    Layer      dataclass inmutable   una capa; al ser inmutable, la estructura no puede cambiar por error
    Solution   dataclass             agrupa con nombre los arrays y números de la solución convergida
    np.ndarray (1D)                  magnitudes en la malla z
    np.ndarray (2D)                  psi2[j, i]: densidad de probabilidad del nivel j en el nodo i

ESTRUCTURA LÓGICA
    reference_structure()  ->  SchrodingerPoisson(capas, T)  ->  .solve(puerta)  ->  Solution

Autor: Jesús García Izquierdo
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import expit

from .carriers import dos_2d, effective_dos, fermi_half_fast, varshni
from .confinement import eigenstates
from .constants import EPS_0, K_B, Q_E

GAP_SLOPE = 1.247              # eV por unidad de fracción de Al (x < 0.45)
OFFSET_RATIO = 0.65            # parte de la diferencia de gaps que corresponde a la banda de conducción


def conduction_offset(x):
    """Discontinuidad de la banda de conducción entre Al_x Ga_(1-x) As y GaAs, en eV."""
    return OFFSET_RATIO * GAP_SLOPE * x


@dataclass(frozen=True)
class Layer:
    name: str
    thickness: float           # nm
    x: float = 0.0             # fracción de aluminio
    donors: float = 0.0        # cm^-3


@dataclass
class Solution:
    z: np.ndarray              # profundidad (nm)
    ec: np.ndarray             # borde de la banda de conducción, con E_F = 0 (eV)
    ev: np.ndarray             # borde de la banda de valencia (eV)
    zq: np.ndarray             # malla de la ventana cuántica (nm)
    levels: np.ndarray         # E_j (eV)
    psi2: np.ndarray           # |psi_j|^2 (1/nm)
    n: np.ndarray              # electrones (cm^-3)
    donors_ionised: np.ndarray # N_D+ (cm^-3)
    field: np.ndarray          # F_z = -dphi/dz (V/nm)
    eps: np.ndarray            # permitividad relativa
    n_j: np.ndarray            # densidad de cada sub-banda (cm^-2)
    n_s: float                 # densidad total del pozo (cm^-2)
    history: list              # mayor cambio de phi en cada iteración (V)
    z_interface: float         # posición de la intercara AlGaAs/GaAs (nm)


def reference_structure(cap=10, doped=30, spacer=20, buffer=500, x=0.3, donors=1e18):
    """Capa superficial de GaAs / AlGaAs dopado / espaciador de AlGaAs sin dopar / GaAs, desde la superficie."""
    return [Layer("cap", cap), Layer("doped", doped, x, donors), Layer("spacer", spacer, x), Layer("GaAs", buffer)]


class SchrodingerPoisson:
    """Diagrama de bandas de una estructura de capas a lo largo de z. Tomamos E_F como origen de energías."""

    surface_level = 0.62       # E_C - E_F fijado por los estados de superficie (eV)
    substrate_level = 0.70     # E_C - E_F fijado por los niveles profundos del sustrato (eV)
    donor_binding = 0.006      # E_C - E_D (eV)

    def __init__(self, layers, temperature=4.2, step=0.25):
        self.temperature, self.step = temperature, step
        length = sum(layer.thickness for layer in layers)
        self.z = np.arange(int(round(length / step)) + 1) * step
        edges = np.cumsum([0] + [layer.thickness for layer in layers])
        self.z_interface = edges[-2]

        # Material a cada lado de cada nodo. Un nodo situado en una intercara toma la media de los dos lados,
        # y así el error de la discretización es proporcional a step^2.
        last = len(layers) - 1
        right = np.clip(np.searchsorted(edges, self.z + 1e-9, side="right") - 1, 0, last)
        left = np.clip(np.searchsorted(edges, self.z - 1e-9, side="right") - 1, 0, last)
        table = np.array([[layer.x, layer.donors] for layer in layers])
        x, self.donors = (0.5 * (table[right] + table[left])).T

        # Interpolación lineal entre GaAs y AlAs (aproximación de cristal virtual).
        self.mass = 0.067 + 0.083 * x
        self.eps = 12.9 - 2.84 * x
        self.offset = conduction_offset(x)
        self.gap = varshni(1.519, 5.405e-4, 204, temperature) + GAP_SLOPE * x
        self.eps_mid = 0.5 * (self.eps[1:] + self.eps[:-1])

        # Calculamos niveles cuantizados solo cerca de la intercara; en el resto usamos la fórmula de 3D en cada punto.
        self.q = np.where((self.z > self.z_interface - 15) & (self.z < self.z_interface + 110))[0]
        self.dos = dos_2d(0.067)

    # ---------------------------------------------------------------- densidades de carga
    # Cada método devuelve la densidad y su derivada respecto a phi, que necesita el método de Newton.
    def _ionised_donors(self, phi):
        kt = K_B * self.temperature
        f = expit(-((phi - self.offset + self.donor_binding) / kt + np.log(2)))
        return self.donors * f, -self.donors * f * (1 - f) / kt

    def _well_electrons(self, phi, reference):
        """Electrones de las sub-bandas. Si phi cambia, suponemos que cada nivel se desplaza lo mismo.

        Si mantuviéramos fija la densidad al resolver Poisson, el ciclo oscilaría sin converger. Con esta
        estimación a primer orden la densidad responde ya dentro de cada resolución.
        """
        phi_ref, levels, psi2 = reference
        kt = K_B * self.temperature
        x = (-levels[:, None] + (phi - phi_ref)[self.q][None]) / kt
        n, dn = np.zeros_like(phi), np.zeros_like(phi)
        n[self.q] = (psi2 * self.dos * kt * np.logaddexp(0, x)).sum(0) * 1e7      # 1/(cm^2 nm) -> cm^-3
        dn[self.q] = (psi2 * self.dos * expit(x)).sum(0) * 1e7
        return n, dn

    def _bulk_electrons(self, phi, kt):
        """Densidad local en 3D, n = N_c F_1/2((E_F - E_C)/kT)."""
        n_c = effective_dos(self.mass, kt / K_B)
        eta = np.clip((phi - self.offset) / kt, -59, 119)
        f = fermi_half_fast(eta)
        return n_c * f, n_c * (fermi_half_fast(eta + 0.01) - f) / 0.01 / kt

    def _charge(self, phi, reference):
        nd, dnd = self._ionised_donors(phi)
        if reference is None:                                 # punto de partida: sin cuantización y suavizado a T baja
            n, dn = self._bulk_electrons(phi, max(K_B * self.temperature, 0.002))
        else:
            n, dn = self._well_electrons(phi, reference)
            nb, dnb = self._bulk_electrons(phi, K_B * self.temperature)
            nb[self.q] = dnb[self.q] = 0                      # la ventana ya la describen los niveles
            n, dn = n + nb, dn + dnb
        return nd - n, dnd - dn

    # ---------------------------------------------------------------- ecuación de Poisson
    def _poisson(self, phi, reference):
        """Iteración de Newton con el potencial fijo en los dos extremos. El residuo es la carga sin compensar."""
        eps = self.eps_mid * EPS_0 / Q_E * 1e12               # pasa de V/nm^2 a cm^-3
        h2 = self.step**2

        def residual(p):
            rho, drho = self._charge(p, reference)
            flux = eps * np.diff(p)
            return np.diff(flux) / h2 + rho[1:-1], drho[1:-1]

        r, dr = residual(phi)
        bands = np.zeros((3, phi.size - 2))
        bands[0, 1:] = bands[2, :-1] = eps[1:-1] / h2
        for _ in range(300):
            bands[1] = -(eps[1:] + eps[:-1]) / h2 + dr
            delta = np.zeros_like(phi)
            delta[1:-1] = solve_banded((1, 1), bands, -r)
            scale = min(1, 0.1 / max(np.abs(delta).max(), 1e-30))       # nunca movemos phi más de 0.1 V de una vez
            for _ in range(25):                               # acortamos el paso si el residuo crece:
                r_new, dr_new = residual(phi + scale * delta) # a 4 K la ocupación del donador es casi un escalón
                if np.linalg.norm(r_new) < np.linalg.norm(r) * (1 + 1e-12):
                    break
                scale *= 0.5
            phi, r, dr = phi + scale * delta, r_new, dr_new
            if np.abs(scale * delta).max() < 1e-11:
                break
        return phi

    def _states(self, phi):
        levels, psi = eigenstates(self.z[self.q], (self.offset - phi)[self.q], self.mass[self.q], 10)
        return levels, psi**2

    # ---------------------------------------------------------------- ciclo autoconsistente
    def solve(self, gate=0.0, tolerance=1e-7, max_iterations=80):
        """Repite estados -> carga -> potencial hasta que phi cambia menos que `tolerance` (V)."""
        phi = np.linspace(-(self.surface_level - gate), -self.substrate_level, self.z.size)
        phi = self._poisson(phi, None)
        history = []
        for _ in range(max_iterations):
            new = self._poisson(phi, (phi, *self._states(phi)))
            history.append(np.abs(new - phi).max())
            phi = new
            if history[-1] < tolerance:
                break
        else:
            raise RuntimeError("El ciclo de Schrödinger-Poisson no ha convergido")

        levels, psi2 = self._states(phi)
        kt = K_B * self.temperature
        n_j = self.dos * kt * np.logaddexp(0, -levels / kt)
        n, _ = self._well_electrons(phi, (phi, levels, psi2))
        bulk, _ = self._bulk_electrons(phi, kt)
        bulk[self.q] = 0
        nd, _ = self._ionised_donors(phi)
        ec = self.offset - phi
        return Solution(self.z, ec, ec - self.gap, self.z[self.q], levels, psi2, n + bulk, nd,
                        -np.gradient(phi, self.z), self.eps, n_j, n_j.sum(), history, self.z_interface)
