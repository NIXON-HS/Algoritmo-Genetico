"""
==============================================================================
MÓDULO: logic
PROPÓSITO: Modelo físico de sala 7x8 (56 m²), 6 focos ovalados, función de costo
           y Algoritmo de TEMPLE SIMULADO (Simulated Annealing).
==============================================================================
"""

from .room_model import RoomModel, LightBulb
from .fitness import CostEvaluator, LightingMetrics
from .optimizer_state import OptimizationState, StateFactory
from .local_search import SimulatedAnnealingOptimizer

__all__ = [
    "RoomModel",
    "LightBulb",
    "CostEvaluator",
    "LightingMetrics",
    "OptimizationState",
    "StateFactory",
    "SimulatedAnnealingOptimizer",
]
