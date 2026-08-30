"""
==============================================================================
MÓDULO: fitness.py
PROPÓSITO: Función de Costo (Loss/Objective Function) para el algoritmo de
           DESCENSO DE COLINAS (Hill Descent / Minimización).
           
           El objetivo del algoritmo es DESCENDER en la superficie de costo:
           - Minimizar el déficit de luz / penumbra (< 300 Lux).
           - Minimizar el gasto de consumo eléctrico (Watts).
           - Minimizar la no-uniformidad y el desperdicio de luz excesiva.
==============================================================================
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from .room_model import RoomModel, LightBulb


@dataclass
class LightingMetrics:
    """
    Estructura de datos con las métricas calculadas para una configuración de 6 focos.
    """
    coverage_pct: float            # Porcentaje de la sala que cumple Lux objetivo (%)
    avg_lux: float                 # Iluminación promedio en la sala (Lux)
    min_lux: float                 # Iluminación mínima (Lux)
    max_lux: float                 # Iluminación máxima (Lux)
    uniformity: float              # Índice de uniformidad (0.0 a 1.0)
    total_power_watts: float       # Potencia total consumida por los 6 focos (Watts)
    estimated_kwh_cost_day: float  # Costo diario estimado ($/día @ 10h/día, $0.15/kWh)
    darkness_cost: float           # Costo por falta de iluminación (penumbra)
    energy_cost: float             # Costo por consumo eléctrico
    excess_lux_cost: float         # Costo por desperdicio de luz
    total_cost: float              # COSTO TOTAL A MINIMIZAR por Descenso de Colinas


class CostEvaluator:
    """
    Evaluador de la Función de Costo / Pérdida para Descenso de Colinas.
    """

    def __init__(
        self,
        room: RoomModel,
        target_lux: float = 300.0,
        weight_darkness: float = 0.55,
        weight_energy: float = 0.30,
        weight_uniformity: float = 0.15,
        kwh_price: float = 0.15,
        hours_per_day: float = 10.0,
    ):
        """
        Inicializa los pesos de la función de costo.

        Parámetros:
            room (RoomModel): Modelo geométrico de la sala de 7m x 8m (56 m²).
            target_lux (float): Iluminación objetivo deseada (ej. 300 Lux).
            weight_darkness (float): Ponderación de penalización por falta de luz en la sala.
            weight_energy (float): Ponderación del costo de consumo eléctrico (Watts).
            weight_uniformity (float): Ponderación por irregularidad/varianza de luz.
        """
        self.room = room
        self.target_lux = float(target_lux)
        self.weight_darkness = float(weight_darkness)
        self.weight_energy = float(weight_energy)
        self.weight_uniformity = float(weight_uniformity)
        self.kwh_price = float(kwh_price)
        self.hours_per_day = float(hours_per_day)

    def evaluate_cost(self, bulbs: List[LightBulb], lux_field: Optional[np.ndarray] = None) -> LightingMetrics:
        """
        Calcula el COSTO TOTAL a MINIMIZAR mediante Descenso de Colinas.

        Retorna:
            LightingMetrics: Contiene métricas físicas y el costo total a minimizar.
        """
        if lux_field is None:
            lux_field = self.room.compute_light_field(bulbs)

        # 1. Análisis de Iluminación y Cobertura
        meets_target = lux_field >= self.target_lux
        coverage_pct = float(np.mean(meets_target) * 100.0)

        # Déficit de iluminación por celda: cuánto falta para llegar a target_lux (normalizado 0 a 1)
        # Si la celda tiene target_lux o más, el déficit es 0
        deficit = np.maximum(0.0, (self.target_lux - lux_field) / self.target_lux)
        darkness_cost = float(np.mean(deficit) * 100.0)

        # Estadísticas
        avg_lux = float(np.mean(lux_field))
        min_lux = float(np.min(lux_field))
        max_lux = float(np.max(lux_field))
        std_lux = float(np.std(lux_field))

        # 2. No-uniformidad (Costo por varianza y zonas sombrías)
        if avg_lux > 1e-6:
            cv = std_lux / avg_lux
            uniformity = float(np.clip(1.0 - cv * 0.5, 0.0, 1.0) * (min_lux / max(avg_lux, 1.0)))
            uniformity = float(np.clip(uniformity, 0.0, 1.0))
        else:
            uniformity = 0.0
        non_uniformity_cost = (1.0 - uniformity) * 100.0

        # 3. Costo por Consumo Eléctrico de los 6 focos
        total_power = sum(bulb.power for bulb in bulbs)
        min_possible_power = RoomModel.NUM_BULBS * LightBulb.MIN_POWER  # 60W
        max_possible_power = RoomModel.NUM_BULBS * LightBulb.MAX_POWER  # 600W

        energy_cost = ((total_power - min_possible_power) / (max_possible_power - min_possible_power)) * 100.0

        daily_kwh = (total_power / 1000.0) * self.hours_per_day
        cost_day = daily_kwh * self.kwh_price

        # 4. Costo por Desperdicio / Exceso de Luz innecesaria (> 2.5x target_lux)
        excess_threshold = self.target_lux * 2.5
        excess_mask = lux_field > excess_threshold
        if np.any(excess_mask):
            excess_lux_cost = float(np.mean((lux_field[excess_mask] - excess_threshold) / self.target_lux) * 25.0)
            excess_lux_cost = min(excess_lux_cost, 40.0)
        else:
            excess_lux_cost = 0.0

        # 5. FUNCIÓN DE COSTO TOTAL A MINIMIZAR (Descenso de Colinas):
        # Costo = Penalización_Oscuridad + Penalización_Energía + Penalización_NoUniformidad + Desperdicio
        total_cost = (
            self.weight_darkness * darkness_cost
            + self.weight_energy * energy_cost
            + self.weight_uniformity * non_uniformity_cost
            + excess_lux_cost
        )

        return LightingMetrics(
            coverage_pct=coverage_pct,
            avg_lux=avg_lux,
            min_lux=min_lux,
            max_lux=max_lux,
            uniformity=uniformity,
            total_power_watts=total_power,
            estimated_kwh_cost_day=cost_day,
            darkness_cost=darkness_cost,
            energy_cost=energy_cost,
            excess_lux_cost=excess_lux_cost,
            total_cost=float(total_cost),
        )


# Alias de compatibilidad
FitnessEvaluator = CostEvaluator

