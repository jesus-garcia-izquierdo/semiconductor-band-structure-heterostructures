"""bandlab: de los electrones independientes al gas de electrones bidimensional.

El paquete sigue el orden de la teoría. Cada módulo responde a una pregunta:

    constants       en qué unidades trabajamos
    carriers        cómo se ocupan los estados (Fermi-Dirac, N_c, neutralidad de carga)
    periodic        qué energías permite un cristal (electrón casi libre, Kronig-Penney)
    confinement     qué estados tiene un electrón en un potencial suave E_C(z)
    heterostructure cómo se combinan los tres anteriores mediante la ecuación de Poisson
    plotting        estilo común de las gráficas, con rótulos en español y en inglés

Autor: Jesús García Izquierdo
"""
