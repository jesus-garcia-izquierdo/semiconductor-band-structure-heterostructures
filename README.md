# Estructura de bandas en semiconductores y gas de electrones 2D en AlGaAs/GaAs: simulación Schrödinger-Poisson en Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)
[![Temas](https://img.shields.io/badge/temas-materia%20condensada%20%7C%20bandas%20%7C%202DEG%20%7C%20Schr%C3%B6dinger--Poisson-blue)](https://github.com/topics/condensed-matter-physics)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures/blob/main/notebooks/quick_start.ipynb)

**Autor:** [Jesús García Izquierdo](https://github.com/jesus-garcia-izquierdo) | Físico e Investigador (M.Sc. student in Condensed Matter Physics).

[Versión en inglés](README.en.md)

## El Problema Físico

Queremos responder a una pregunta concreta: cómo se consigue que los electrones de un cristal se muevan solo en un plano. Para llegar a ella partimos del problema más general, el de todos los electrones de un sólido, y vamos añadiendo una hipótesis en cada paso.

**Escenario.** Consideramos un sólido cristalino con unos $10^{23}$ electrones de valencia, que son los *objetos* de estudio. Sobre ellos actúa un *campo*, el potencial electrostático. Una parte la crean los iones de la red, y otra las impurezas, las intercaras y las tensiones aplicadas. El *acoplamiento* es la carga, de modo que un electrón en un punto de potencial $\phi$ tiene energía $-e\phi$. Los *observables* que buscamos son las energías permitidas y la densidad de electrones. El sólido está en equilibrio con unos contactos, que fijan su temperatura y su nivel de Fermi $E_F$.

**1. De N electrones a uno.** El hamiltoniano completo no puede resolverse, porque la función de onda depende de las coordenadas de todos los electrones a la vez. Lo simplificamos en dos pasos. Los iones pesan más de diez mil veces más que un electrón y apenas se mueven mientras los electrones se reajustan, así que los tomamos como fijos (*aproximación adiabática*). Después sustituimos la repulsión entre electrones por la que ejerce su densidad media (*campo medio*). El hamiltoniano se convierte en una suma de términos de un solo electrón, y basta con resolver

$$\left[-\frac{\hbar^2}{2m}\nabla^2+U(\mathbf r)\right]\psi_\alpha=E_\alpha\psi_\alpha .$$

**2. Cómo se ocupan los estados.** Conocidas las energías, necesitamos saber cuántos electrones hay en cada una. Los electrones son fermiones y en cada estado cabe como máximo uno. Un estado vacío tiene peso 1 y uno ocupado tiene peso $e^{-(E-E_F)/k_BT}$. La ocupación media es el segundo peso dividido por la suma de los dos, y obtenemos la distribución de Fermi-Dirac $f(E)$. Si llamamos $g(E)$ al número de estados que hay a cada energía, la densidad de electrones es

$$n=\int g(E)\,f(E)\,dE,\qquad f(E)=\frac{1}{e^{(E-E_F)/k_BT}+1}.$$

**3. Qué energías permite un cristal.** El potencial de los iones se repite de celda en celda. El teorema de Bloch muestra que, por esa simetría, los estados se agrupan en bandas de energía separadas por gaps. El número de electrones por celda decide si la última banda queda a medio llenar o completa, y con ello si el sólido es metal, aislante o semiconductor. Cerca del borde de una banda la energía es una parábola, igual que la de un electrón libre, y resumimos el efecto de la red en una masa efectiva $m^*$.

**4. Cómo se curvan las bandas.** Añadimos ahora un potencial $\phi(z)$ que varía despacio, como el que crean las impurezas. Su efecto es desplazar el borde de la banda de conducción, $E_C(z)=E_C^0(z)-e\phi(z)$. Si derivamos dos veces y usamos la ecuación de Poisson, obtenemos $d^2E_C/dz^2=e\rho/\varepsilon$. La curvatura de la banda nos dice qué carga hay en cada punto.

**5. El caso particular.** Unimos dos semiconductores, AlGaAs y GaAs, y colocamos los donadores solo en el primero (*dopaje modulado*). Sus electrones pasan al GaAs, donde la energía es menor. Los iones que dejan atrás crean un campo que los retiene junto a la intercara. En la dirección perpendicular el movimiento queda cuantizado en niveles $E_j$, y en el plano sigue siendo libre,

$$E=E_j+\frac{\hbar^2k_\parallel^2}{2m^*}.$$

Si solo está ocupado el primer nivel, los electrones no pueden cambiar de estado en la dirección perpendicular y se mueven únicamente en el plano. Hemos obtenido un **gas de electrones bidimensional (2DEG)**, en el que se basan los transistores HEMT y en el que se descubrió el efecto Hall cuántico fraccionario. Como los electrones crean parte del potencial que los confina, resolvemos juntas las ecuaciones de Schrödinger y Poisson y repetimos el cálculo hasta que el potencial deja de cambiar.

## Modelos y Resultados

Cada script corresponde a un paso del razonamiento anterior y se apoya en los que lo preceden.

| Script | Concepto físico | Resultado |
|---|---|---|
| [`01_fermi_dirac_and_dos.py`](simulations/01_fermi_dirac_and_dos.py) | Distribución de Fermi-Dirac y densidad de estados en 1D, 2D y 3D | Transición de anchura $4k_BT$; en 2D la densidad de estados es constante |
| [`02_bands_and_gaps.py`](simulations/02_bands_and_gaps.py) | Electrón casi libre, Kronig-Penney y enlace fuerte | Gap de 1,20 eV, igual a $2\lvert U_G\rvert$; anchura de minibanda $\propto e^{-\kappa b}$, con 0,533 nm⁻¹ frente a 0,532 teórico |
| [`03_semiconductor_carriers.py`](simulations/03_semiconductor_carriers.py) | Electrones, huecos, dopaje y neutralidad | Congelación, saturación y régimen intrínseco en Si:P |
| [`04_triangular_well.py`](simulations/04_triangular_well.py) | Pozo triangular comparado con la solución exacta de Airy | Primeros niveles a 56,6, 99,0 y 133,7 meV, con error menor del 0,01 % |
| [`05_heterostructure_2deg.py`](simulations/05_heterostructure_2deg.py) | Diagrama de bandas autoconsistente a 4,2 K | $n_s=3{,}63\times10^{11}$ cm⁻², una sola sub-banda ocupada; el 12 % de los electrones cedidos llega al gas |
| [`06_gate_and_design.py`](simulations/06_gate_and_design.py) | Tensión de puerta, espesores, aluminio y temperatura | Umbral a −0,36 V; saturación en $4{,}06\times10^{11}$ cm⁻² |
| [`tests/test_physics.py`](tests/test_physics.py) | Límites exactos y leyes de conservación | 6 pruebas: Gauss, neutralidad, acción de masas, Airy, gap $2\lvert U_G\rvert$ e integral de Fermi |

<!-- ESPACIO PARA GIF/IMAGEN: previsualización del proyecto. Se incluye figures/es/gate_sweep.gif; puede sustituirse por otra captura. -->
<p align="center"><img src="figures/es/gate_sweep.gif" width="640" alt="Diagrama de bandas y gas de electrones 2D al variar la tensión de puerta"></p>
<p align="center"><em>Borde de la banda de conducción y densidad de probabilidad de los electrones al variar la tensión de puerta. Cuando el nivel supera E<sub>F</sub>, el gas desaparece.</em></p>

| Diagrama de bandas a 4,2 K | Estados confinados en la intercara |
|---|---|
| ![Diagrama de bandas AlGaAs/GaAs](figures/es/r_bandas.png) | ![Pozo de la intercara](figures/es/r_pozo.png) |

**Límites del modelo.** Los valores dependen de la energía fijada en la superficie (0,62 eV) y de la profundidad supuesta para los donadores (6 meV). No se incluyen intercambio, correlación ni centros DX.

## Puesta en marcha

Requisitos: Python 3.10 o posterior, NumPy, SciPy, Matplotlib y Pillow. Con las tres primeras órdenes descargamos el proyecto e instalamos lo necesario. La cuarta calcula solo la heteroestructura, la quinta ejecuta todas las simulaciones y la última comprueba los resultados.

```bash
git clone https://github.com/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures.git
cd semiconductor-band-structure-heterostructures
pip install -r requirements.txt
python simulations/05_heterostructure_2deg.py
python run_all.py
python tests/test_physics.py
```

`run_all.py` tarda alrededor de medio minuto. Guarda las gráficas en `figures/` y los números en `results/results.json`. También puede usarse el [cuaderno en Google Colab](https://colab.research.google.com/github/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures/blob/main/notebooks/quick_start.ipynb), sin instalar nada.

```text
bandlab/             modelos físicos: ocupación, bandas, confinamiento y Schrödinger-Poisson
simulations/         seis scripts numerados en el orden de la teoría
tests/               comprobaciones frente a resultados exactos
notebooks/           cuaderno interactivo
figures/             gráficas en español (es) e inglés (en)
documents_spanish/   teoría en español: PDF y fuentes LaTeX
documents_english/   teoría en inglés: PDF y fuentes LaTeX
```

## Documentación Teórica

La teoría avanza de lo general a lo particular en seis partes: sistema de N electrones, estadística, potencial periódico, semiconductores, heteroestructuras y resultados. En cada parte explicamos primero qué problema aparece y después el concepto que lo resuelve. Cada fórmula se deduce o se motiva, y al final hay ejercicios resueltos.

- **Español:** [Estructura de bandas y gas de electrones bidimensional (PDF)](documents_spanish/estructura_de_bandas_y_gas_2d.pdf)
- **Inglés:** [Band structure and two-dimensional electron gas (PDF)](documents_english/band_structure_and_2d_electron_gas.pdf)

Las fuentes LaTeX están en la carpeta `latex/` de cada idioma y se compilan con XeLaTeX.

## Cómo citar

```bibtex
@software{garcia_izquierdo_band_structure_2026,
  author = {García Izquierdo, Jesús},
  title  = {Estructura de bandas en semiconductores y gas de electrones 2D en AlGaAs/GaAs},
  year   = {2026},
  url    = {https://github.com/jesus-garcia-izquierdo/semiconductor-band-structure-heterostructures}
}
```
