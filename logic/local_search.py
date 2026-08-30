"""
==============================================================================
MÓDULO: local_search.py
PROPÓSITO: Implementación del ALGORITMO DE TEMPLE SIMULADO (Simulated Annealing)
           para la optimización de ubicación, orientación y potencia de los
           6 focos ovalados en la sala de 56 m² (7x8).
==============================================================================
"""

import math
import random
from typing import Generator, Tuple, Dict, Any, List, Optional

from .room_model import RoomModel
from .fitness import CostEvaluator
from .optimizer_state import OptimizationState, StateFactory


class SimulatedAnnealingOptimizer:
    """
    Algoritmo de Temple Simulado (Recocido Simulado / Simulated Annealing).
    
    Permite escapar de óptimos locales aceptando estados de mayor costo
    con la probabilidad termodinámica de Boltzmann:
        P(aceptar) = exp(-ΔE / T)  donde ΔE = Costo_nuevo - Costo_actual > 0
    """

    def __init__(
        self,
        room: RoomModel,
        evaluator: CostEvaluator,
        initial_temp: float = 40.0,
        cooling_rate: float = 0.980,
        min_temp: float = 0.05,
        step_pos: float = 0.45,       # metros
        step_angle: float = 20.0,     # grados
        step_power: float = 6.0,      # Watts
        max_iterations: int = 300,
        schedule_type: str = "geometric",  # 'geometric', 'exponential', 'reheating'
    ):
        self.room = room
        self.evaluator = evaluator
        self.initial_temp = float(initial_temp)
        self.cooling_rate = float(cooling_rate)
        self.min_temp = float(min_temp)
        self.step_pos = float(step_pos)
        self.step_angle = float(step_angle)
        self.step_power = float(step_power)
        self.max_iterations = int(max_iterations)
        self.schedule_type = schedule_type
        self.should_stop = False

    def stop(self):
        """Detiene la ejecución del temple."""
        self.should_stop = True

    def run_generator(
        self, initial_state: OptimizationState
    ) -> Generator[Tuple[int, OptimizationState, OptimizationState, str, Dict[str, Any]], None, None]:
        """
        Ejecuta el Temple Simulado paso a paso para animación interactiva en tiempo real.
        """
        self.should_stop = False
        current_state = initial_state.clone()
        if current_state.metrics is None:
            current_state.metrics = self.evaluator.evaluate_cost(current_state.bulbs)

        best_state = current_state.clone()
        temperature = float(self.initial_temp)

        improvements = 0
        worse_accepted = 0
        rejected = 0

        yield 0, current_state, best_state, f"Inicio de Temple Simulado (T₀ = {temperature:.1f}, Costo: {current_state.cost:.2f})", {
            "status": "running",
            "temperature": temperature,
            "delta_cost": 0.0,
            "boltzmann_prob": 1.0,
            "improvements": 0,
            "worse_accepted": 0,
            "modified_indices": [],
            "action_type": "inicio",
            "step_details": f"Temple iniciado con T₀ = {temperature:.1f}"
        }

        for iteration in range(1, self.max_iterations + 1):
            if self.should_stop or temperature <= self.min_temp:
                break

            # Escalamiento adaptativo del paso según la temperatura (mayor exploración al inicio)
            temp_ratio = max(0.15, min(1.0, temperature / self.initial_temp))
            cur_step_pos = self.step_pos * math.sqrt(temp_ratio)
            cur_step_angle = self.step_angle * math.sqrt(temp_ratio)
            cur_step_power = self.step_power * math.sqrt(temp_ratio)

            # Generar estado vecino
            candidate = StateFactory.perturb_state(
                current_state=current_state,
                room=self.room,
                evaluator=self.evaluator,
                step_pos=cur_step_pos,
                step_angle=cur_step_angle,
                step_power=cur_step_power,
                perturb_all=(random.random() < 0.25 * temp_ratio)
            )

            delta_e = candidate.cost - current_state.cost  # ΔE = Costo_candidato - Costo_actual
            mod_idx_str = ", ".join([f"Foco {i+1}" for i in candidate.modified_indices])

            action = "descarte"
            prob = 0.0

            if delta_e < 0:
                # 1. Mejora (Costo menor): SIEMPRE se acepta
                current_state = candidate
                improvements += 1
                prob = 1.0
                action = "descenso"

                if current_state.cost < best_state.cost:
                    best_state = current_state.clone()

                msg = f"Paso {iteration}: Mejora aceptada con {mod_idx_str} (-{abs(delta_e):.2f} pts) [T={temperature:.2f}] ➔ Costo: {current_state.cost:.2f}"
                details = f"{mod_idx_str}: Costo bajó -{abs(delta_e):.2f} pts (Aceptado con P=100%)."
            else:
                # 2. Empeoramiento (Costo mayor): Aceptación probabilística de Boltzmann
                prob = math.exp(-delta_e / max(1e-5, temperature))
                r = random.random()

                if r < prob:
                    # Se acepta para escapar de óptimos locales
                    current_state = candidate
                    worse_accepted += 1
                    action = "escape_boltzmann"
                    msg = f"Paso {iteration}: Escape Boltzmann {mod_idx_str} (+{delta_e:.2f} pts, P={prob*100:.1f}%) [T={temperature:.2f}]"
                    details = f"{mod_idx_str}: Peor aceptado con P={prob*100:.1f}% para escapar de mínimo local."
                else:
                    # Se rechaza
                    rejected += 1
                    action = "descarte"
                    msg = f"Paso {iteration}: Descartado {mod_idx_str} (+{delta_e:.2f} pts, P={prob*100:.1f}%) [T={temperature:.2f}]"
                    details = f"{mod_idx_str}: Rechazado (+{delta_e:.2f} pts, P={prob*100:.1f}%)."

            # Esquema de enfriamiento de temperatura
            if self.schedule_type == "geometric":
                temperature *= self.cooling_rate
            elif self.schedule_type == "reheating":
                # Recalentamiento suave si se estanca
                if iteration % 60 == 0:
                    temperature = min(self.initial_temp * 0.7, temperature * 1.5)
                else:
                    temperature *= self.cooling_rate
            else:
                temperature *= self.cooling_rate

            yield iteration, current_state, best_state, msg, {
                "status": "running",
                "temperature": temperature,
                "delta_cost": delta_e,
                "boltzmann_prob": prob,
                "improvements": improvements,
                "worse_accepted": worse_accepted,
                "rejected": rejected,
                "modified_indices": candidate.modified_indices,
                "action_type": action,
                "step_details": details
            }

        yield self.max_iterations, best_state, best_state, f"Temple Simulado Finalizado (T_final = {temperature:.2f}) ➔ Mínimo Costo: {best_state.cost:.2f}", {
            "status": "finished",
            "temperature": temperature,
            "delta_cost": 0.0,
            "boltzmann_prob": 0.0,
            "improvements": improvements,
            "worse_accepted": worse_accepted,
            "rejected": rejected,
            "modified_indices": [],
            "action_type": "completado",
            "step_details": f"Temple completado: {improvements} mejoras y {worse_accepted} escapes de Boltzmann."
        }
