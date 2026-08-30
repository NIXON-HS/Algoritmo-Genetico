"""
==============================================================================
MÓDULO: optimizer_state.py
PROPÓSITO: Representación del estado de los 6 focos, historial de trayectorias
           y generación de vecindarios con rastreo de focos modificados
           para el algoritmo de DESCENSO DE COLINAS (Hill Descent).
==============================================================================
"""

import random
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .room_model import RoomModel, LightBulb
from .fitness import CostEvaluator, LightingMetrics


@dataclass
class OptimizationState:
    """
    Estado de una configuración de iluminación compuesta por 6 focos.
    """
    bulbs: List[LightBulb]
    metrics: Optional[LightingMetrics] = None
    modified_indices: List[int] = field(default_factory=list)
    previous_positions: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def cost(self) -> float:
        """Retorna el costo total que el algoritmo de descenso busca minimizar."""
        return self.metrics.total_cost if self.metrics else float("inf")

    def clone(self) -> "OptimizationState":
        """Copia profunda del estado."""
        cloned_bulbs = [b.clone() for b in self.bulbs]
        prev_pos = [(b.x, b.y) for b in self.bulbs]
        return OptimizationState(
            bulbs=cloned_bulbs,
            metrics=self.metrics,
            modified_indices=list(self.modified_indices),
            previous_positions=prev_pos
        )


class StateFactory:
    """
    Fábrica y operador de vecindarios continuos para Descenso de Colinas.
    """

    @staticmethod
    def create_random_state(room: RoomModel, evaluator: CostEvaluator) -> OptimizationState:
        """
        Genera una configuración inicial aleatoria de los 6 focos en la sala de 7x8m.
        """
        bulbs = []
        for _ in range(room.NUM_BULBS):
            x = random.uniform(0.7, room.width - 0.7)
            y = random.uniform(0.7, room.height - 0.7)
            angle = random.uniform(0.0, 180.0)
            power = random.uniform(30.0, 70.0)
            bulbs.append(LightBulb(x=x, y=y, angle_deg=angle, power=power))

        state = OptimizationState(
            bulbs=bulbs,
            modified_indices=list(range(len(bulbs))),
            previous_positions=[(b.x, b.y) for b in bulbs]
        )
        state.metrics = evaluator.evaluate_cost(state.bulbs)
        return state

    @staticmethod
    def create_grid_preset_state(room: RoomModel, evaluator: CostEvaluator) -> OptimizationState:
        """
        Genera una configuración inicial en cuadrícula simétrica de 2x3 (6 focos).
        """
        bulbs = []
        xs = [room.width * (1.0 / 3.0), room.width * (2.0 / 3.0)]       # 2.33m, 4.66m
        ys = [room.height * (1.0 / 4.0), room.height * (2.0 / 4.0), room.height * (3.0 / 4.0)] # 2m, 4m, 6m

        angles = [0.0, 45.0, 90.0, 135.0, 0.0, 90.0]
        idx = 0
        for y in ys:
            for x in xs:
                bulbs.append(LightBulb(
                    x=x,
                    y=y,
                    angle_deg=angles[idx % len(angles)],
                    power=45.0
                ))
                idx += 1

        state = OptimizationState(
            bulbs=bulbs,
            modified_indices=list(range(len(bulbs))),
            previous_positions=[(b.x, b.y) for b in bulbs]
        )
        state.metrics = evaluator.evaluate_cost(state.bulbs)
        return state

    @staticmethod
    def perturb_state(
        current_state: OptimizationState,
        room: RoomModel,
        evaluator: CostEvaluator,
        step_pos: float = 0.35,      # metros
        step_angle: float = 15.0,    # grados
        step_power: float = 5.0,     # Watts
        perturb_all: bool = False,
    ) -> OptimizationState:
        """
        Genera un vecino aplicando perturbaciones en posición, ángulo y potencia de los focos,
        guardando las posiciones previas y los focos alterados para visualización paso a paso.
        """
        new_state = current_state.clone()
        new_state.previous_positions = [(b.x, b.y) for b in current_state.bulbs]

        if perturb_all:
            indices = list(range(len(new_state.bulbs)))
        else:
            k = 1 if random.random() < 0.70 else 2
            indices = random.sample(range(len(new_state.bulbs)), k)

        new_state.modified_indices = indices

        for i in indices:
            bulb = new_state.bulbs[i]

            # Perturbación de posición continua
            dx = random.gauss(0, step_pos * 0.5)
            dy = random.gauss(0, step_pos * 0.5)
            bulb.x = max(0.25, min(room.width - 0.25, bulb.x + dx))
            bulb.y = max(0.25, min(room.height - 0.25, bulb.y + dy))

            # Perturbación de ángulo de rotación
            d_angle = random.gauss(0, step_angle * 0.5)
            bulb.angle_deg = (bulb.angle_deg + d_angle) % 180.0

            # Perturbación de potencia (Watts)
            d_power = random.gauss(0, step_power * 0.5)
            bulb.power = max(LightBulb.MIN_POWER, min(LightBulb.MAX_POWER, bulb.power + d_power))

        new_state.metrics = evaluator.evaluate_cost(new_state.bulbs)
        return new_state

    @staticmethod
    def generate_neighborhood(
        current_state: OptimizationState,
        room: RoomModel,
        evaluator: CostEvaluator,
        neighborhood_size: int = 15,
        step_pos: float = 0.35,
        step_angle: float = 15.0,
        step_power: float = 5.0,
    ) -> List[OptimizationState]:
        """
        Genera el conjunto de candidatos vecinos para evaluar en el paso de Descenso de Colinas.
        """
        neighbors = []
        for _ in range(neighborhood_size):
            neighbor = StateFactory.perturb_state(
                current_state=current_state,
                room=room,
                evaluator=evaluator,
                step_pos=step_pos,
                step_angle=step_angle,
                step_power=step_power,
                perturb_all=(random.random() < 0.25)
            )
            neighbors.append(neighbor)
        return neighbors
