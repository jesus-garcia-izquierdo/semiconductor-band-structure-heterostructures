"""Estilo común de las gráficas. Cada una se dibuja dos veces, con rótulos en español y en inglés.

Código de colores, el mismo que en los documentos: electrones en azul, iones en rojo, huecos en verde,
nivel de Fermi en dorado y potencial en violeta.

Autor: Jesús García Izquierdo
"""
import json
import locale
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
ELECTRON, ION, HOLE, FERMI, FIELD = "#1D4FBF", "#C8322B", "#008A82", "#B97A00", "#7A35A8"
GREY, LIGHT = "#6B7280", "#E5E7EB"
LANGUAGES = ("es", "en")

for _file in (ROOT / "documents_spanish/latex/fonts").glob("*.otf"):
    font_manager.fontManager.addfont(str(_file))
plt.rcParams.update({
    "font.family": "Inter", "font.size": 7, "mathtext.fontset": "cm", "axes.edgecolor": GREY, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelcolor": "#1C1F24", "ytick.labelcolor": "#1C1F24", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .6, "ytick.major.width": .6, "axes.formatter.use_locale": True, "lines.linewidth": 1.4,
    "pdf.fonttype": 3, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelpad": 2})


class Labels:
    """Elige el texto del idioma en curso: t("energía", "energy")."""

    def __init__(self, language):
        self.language = language
        point = "," if language == "es" else "."              # separador decimal de los ejes
        locale._override_localeconv = {"decimal_point": point, "thousands_sep": "", "grouping": []}

    def __call__(self, spanish, english):
        return spanish if self.language == "es" else english

    def number(self, value, fmt):
        text = format(value, fmt)
        return text.replace(".", ",") if self.language == "es" else text


def figure(height, *shape, width=86, **options):
    """Figura con el tamaño dado en milímetros (86 mm es una columna de los documentos)."""
    return plt.subplots(*shape, figsize=(width / 25.4, height / 25.4), layout="constrained", **options)


def save(fig, name, language):
    """Guarda un PDF vectorial junto al LaTeX de cada documento y un PNG en figures/ para el README."""
    folder = ROOT / "figures" / language
    folder.mkdir(parents=True, exist_ok=True)
    document = ROOT / {"es": "documents_spanish", "en": "documents_english"}[language] / "latex" / "figs"
    document.mkdir(parents=True, exist_ok=True)
    fig.savefig(document / f"{name}.pdf", metadata={"Author": "Jesús García Izquierdo", "Creator": None, "Producer": None})
    fig.savefig(folder / f"{name}.png", dpi=220)
    plt.close(fig)


def record(section, values):
    """Guarda en results/results.json los números que se citan en los documentos."""
    path = ROOT / "results" / "results.json"
    path.parent.mkdir(exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = values
    path.write_text(json.dumps(data, indent=1, sort_keys=True, default=float))
    print(f"[{section}]", json.dumps(values, default=lambda v: float(f"{float(v):.6g}")))
