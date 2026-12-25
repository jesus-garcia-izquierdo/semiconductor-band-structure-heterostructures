"""Ejecuta todas las simulaciones en el orden de la teoría.

Las gráficas se guardan en figures/ y los números en results/results.json.

Autor: Jesús García Izquierdo
"""
import runpy
import time
from pathlib import Path

for script in sorted((Path(__file__).parent / "simulations").glob("0*.py")):
    start = time.time()
    print(f"\n=== {script.name}")
    runpy.run_path(str(script), run_name="__main__")
    print(f"    {time.time() - start:.1f} s")
