"""
==============================================================================
MÓDULO: room_model.py
PROPÓSITO: Modelo físico-geométrico de una sala de 7m x 8m (56 m²) y cálculo
           vectorizado del campo de iluminación de 6 focos con haz ovalado/elíptico.
==============================================================================
"""

import math
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class LightBulb:
    """
    Representa un foco de iluminación con haz ovalado/elíptico.

    Atributos:
        x (float): Posición en el eje X dentro de la sala (0.0 a 7.0 metros).
        y (float): Posición en el eje Y dentro de la sala (0.0 a 8.0 metros).
        angle_deg (float): Ángulo de rotación del haz ovalado en grados (0° a 180°).
        power (float): Potencia eléctrica del foco en Watts (10.0W a 100.0W).
    """
    x: float
    y: float
    angle_deg: float = 0.0
    power: float = 50.0

    MIN_POWER: float = 10.0
    MAX_POWER: float = 100.0

    @property
    def semi_major_axis(self) -> float:
        """Semieje mayor del haz ovalado en metros (proporcional a la potencia)."""
        scale = math.sqrt(max(self.MIN_POWER, self.power) / 50.0)
        return 1.85 * scale

    @property
    def semi_minor_axis(self) -> float:
        """Semieje menor del haz ovalado en metros (proporcional a la potencia)."""
        scale = math.sqrt(max(self.MIN_POWER, self.power) / 50.0)
        return 1.05 * scale

    @property
    def peak_lux(self) -> float:
        """Intensidad lumínica pico en el centro del foco (Lux)."""
        # A 50W genera aprox 550 Lux pico en el suelo
        return 11.0 * max(self.MIN_POWER, self.power)

    def clone(self) -> "LightBulb":
        """Crea una copia profunda del foco."""
        return LightBulb(
            x=self.x,
            y=self.y,
            angle_deg=self.angle_deg,
            power=self.power
        )

    def get_ellipse_contour(self, num_points: int = 40, sigma_level: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Genera las coordenadas (X, Y) del contorno elíptico del haz para visualización.
        """
        t = np.linspace(0, 2 * np.pi, num_points)
        a = self.semi_major_axis * sigma_level
        b = self.semi_minor_axis * sigma_level

        # Coordenadas elípticas locales
        x_local = a * np.cos(t)
        y_local = b * np.sin(t)

        # Rotación y traslación
        rad = math.radians(self.angle_deg)
        cos_rad = math.cos(rad)
        sin_rad = math.sin(rad)

        x_rot = x_local * cos_rad - y_local * sin_rad + self.x
        y_rot = x_local * sin_rad + y_local * cos_rad + self.y

        return x_rot, y_rot


class RoomModel:
    """
    Modelo de la sala rectangular de 7m x 8m (Área = 56 m²).
    Permite calcular de forma vectorial ultra rápida el mapa de iluminancia (Lux)
    producido por los 6 focos.
    """

    DEFAULT_WIDTH: float = 7.0   # metros
    DEFAULT_HEIGHT: float = 8.0  # metros
    NUM_BULBS: int = 6

    def __init__(self, width: float = DEFAULT_WIDTH, height: float = DEFAULT_HEIGHT, resolution: float = 0.1):
        """
        Inicializa la sala y la malla de muestreo continua.

        Parámetros:
            width (float): Ancho de la sala en metros (7.0 m).
            height (float): Largo de la sala en metros (8.0 m).
            resolution (float): Paso de discretización de la malla en metros (ej. 0.1 m -> 70x80 = 5600 puntos).
        """
        self.width = float(width)
        self.height = float(height)
        self.area = self.width * self.height
        self.resolution = resolution

        # Coordenadas 1D
        self.x_coords = np.arange(0.0, self.width + self.resolution * 0.5, self.resolution)
        self.y_coords = np.arange(0.0, self.height + self.resolution * 0.5, self.resolution)

        # Malla 2D (Meshgrid)
        self.grid_x, self.grid_y = np.meshgrid(self.x_coords, self.y_coords)
        self.total_cells = self.grid_x.size

    def compute_light_field(self, bulbs: List[LightBulb]) -> np.ndarray:
        """
        Calcula el campo de iluminancia acumulado (en Lux) en cada punto (x, y) de la sala.

        Parámetros:
            bulbs (List[LightBulb]): Lista con los 6 focos.

        Retorna:
            np.ndarray: Matriz 2D con la iluminación total en cada celda de la sala.
        """
        lux_field = np.zeros_like(self.grid_x, dtype=np.float64)

        for bulb in bulbs:
            # Desplazamiento relativo respecto al foco
            dx = self.grid_x - bulb.x
            dy = self.grid_y - bulb.y

            rad = math.radians(bulb.angle_deg)
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)

            # Transformación al marco de coordenadas local del haz ovalado
            x_prime = dx * cos_a + dy * sin_a
            y_prime = -dx * sin_a + dy * cos_a

            a = bulb.semi_major_axis
            b = bulb.semi_minor_axis

            # Distancia elíptica normalizada al cuadrado
            d_ellip_sq = (x_prime / a) ** 2 + (y_prime / b) ** 2

            # Modelo de atenuación física continua (Lorentziana + Gaussiana)
            # Produce caída suave y natural de la iluminación ovalada
            attenuation = (1.0 / (1.0 + 0.75 * d_ellip_sq)) * np.exp(-0.35 * d_ellip_sq)
            lux_field += bulb.peak_lux * attenuation

        return lux_field
