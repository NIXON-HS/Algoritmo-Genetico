"""
==============================================================================
ARCHIVO: main.py
PROPÓSITO: Punto de entrada principal para ejecutar la aplicación de
           Optimización de Iluminación y Costo Eléctrico (56 m², 6 focos ovalados)
           mediante Algoritmos de Búsqueda Local (Hill Climbing, Simulated Annealing).
==============================================================================
"""

import sys
import os

# Asegurar que el directorio raíz del módulo esté en el path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from gui.app import App


def main():
    """
    Función principal que instancia la aplicación gráfica e inicia el bucle de eventos.
    """
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
