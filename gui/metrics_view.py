"""
==============================================================================
MÓDULO: metrics_view.py
PROPÓSITO: Visualización de métricas analíticas, tabla de los 6 focos y gráfica
           de convergencia del TEMPLE SIMULADO (Costo y Temperatura).
==============================================================================
"""

import tkinter as tk
from tkinter import ttk
from typing import List, Optional
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

from logic.fitness import LightingMetrics
from logic.optimizer_state import OptimizationState


class MetricsView(tk.Frame):
    """
    Panel de visualización de métricas analíticas y curvas de convergencia de Temple Simulado.
    """

    def __init__(self, parent: tk.Widget, **kwargs):
        super().__init__(parent, bg="#ffffff", **kwargs)

        self.history_iterations: List[int] = []
        self.history_cost: List[float] = []
        self.history_temp: List[float] = []
        self.history_coverage: List[float] = []
        self.history_power: List[float] = []

        self._create_widgets()

    def _create_widgets(self):
        """Crea la gráfica de convergencia y la tabla de los 6 focos."""
        self.columnconfigure(0, weight=1)

        # -------------------------------------------------------------
        # 1. GRÁFICA DE CONVERGENCIA (COSTO Y TEMPERATURA)
        # -------------------------------------------------------------
        plot_frame = tk.LabelFrame(
            self, text="Convergencia de Temple Simulado (Costo y Temperatura)",
            font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#1e293b",
            padx=8, pady=8, bd=1, relief=tk.SOLID
        )
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 6))

        self.fig, (self.ax_cost_plot, self.ax_metrics) = plt.subplots(
            2, 1, figsize=(5.0, 3.2), dpi=95, facecolor="#ffffff", sharex=True
        )
        self.fig.subplots_adjust(left=0.14, right=0.92, top=0.90, bottom=0.15, hspace=0.30)

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas_plot.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self._setup_axes()

        # -------------------------------------------------------------
        # 2. TABLA DE ESTADO DE LOS 6 FOCOS
        # -------------------------------------------------------------
        table_frame = tk.LabelFrame(
            self, text="Parámetros de los 6 Focos (56 m²)",
            font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#1e293b",
            padx=8, pady=8, bd=1, relief=tk.SOLID
        )
        table_frame.pack(fill=tk.X, padx=8, pady=(4, 6))

        columns = ("foco", "pos", "angulo", "potencia", "alcance")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=6)
        self.tree.heading("foco", text="Foco")
        self.tree.heading("pos", text="Pos (X, Y) m")
        self.tree.heading("angulo", text="Ángulo θ")
        self.tree.heading("potencia", text="Potencia (W)")
        self.tree.heading("alcance", text="Haz Oval (a × b)")

        self.tree.column("foco", width=55, anchor="center")
        self.tree.column("pos", width=105, anchor="center")
        self.tree.column("angulo", width=75, anchor="center")
        self.tree.column("potencia", width=95, anchor="center")
        self.tree.column("alcance", width=110, anchor="center")

        self.tree.pack(fill=tk.X, expand=True)

    def _setup_axes(self):
        """Configura los ejes visuales con tema claro elegante."""
        for ax in (self.ax_cost_plot, self.ax_metrics):
            ax.set_facecolor("#f8fafc")
            ax.grid(True, linestyle=":", alpha=0.6, color="#cbd5e1")
            ax.tick_params(colors="#475569", labelsize=7.5)

        self.ax_cost_plot.set_ylabel("Costo (pts)", color="#e11d48", fontsize=8, weight="bold")
        self.ax_metrics.set_ylabel("Cob % / Watts", color="#0284c7", fontsize=8, weight="bold")
        self.ax_metrics.set_xlabel("Iteración (Paso de Temple)", color="#475569", fontsize=8)

        # Eje gemelo para la curva de temperatura
        self.ax_temp = self.ax_cost_plot.twinx()
        self.ax_temp.set_ylabel("Temp (T)", color="#f59e0b", fontsize=8, weight="bold")
        self.ax_temp.tick_params(colors="#d97706", labelsize=7.0)

        self.line_cost, = self.ax_cost_plot.plot([], [], color="#e11d48", linewidth=2.0, label="Costo C(S)")
        self.line_temp, = self.ax_temp.plot([], [], color="#f59e0b", linewidth=1.4, linestyle=":", label="Temp (T)")

        self.line_cov, = self.ax_metrics.plot([], [], color="#16a34a", linewidth=1.6, label="Cob % (Luz)")
        self.line_power, = self.ax_metrics.plot([], [], color="#0284c7", linewidth=1.6, linestyle="--", label="Watts (Gasto)")

        # Leyendas combinadas
        lines_top = [self.line_cost, self.line_temp]
        labels_top = [l.get_label() for l in lines_top]
        self.ax_cost_plot.legend(lines_top, labels_top, loc="upper right", facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#0f172a", fontsize=7.5)
        self.ax_metrics.legend(loc="center right", facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#0f172a", fontsize=7.5)

    def reset_history(self):
        """Limpia el historial de temple."""
        self.history_iterations.clear()
        self.history_cost.clear()
        self.history_temp.clear()
        self.history_coverage.clear()
        self.history_power.clear()
        self._update_plot()

    def record_step(self, iteration: int, state: OptimizationState, temperature: float = 0.0):
        """Registra un paso de temple simulado."""
        if state is None or state.metrics is None:
            return

        self.history_iterations.append(iteration)
        self.history_cost.append(state.metrics.total_cost)
        self.history_temp.append(temperature)
        self.history_coverage.append(state.metrics.coverage_pct)
        self.history_power.append(state.metrics.total_power_watts)

        self.update_table(state)
        self._update_plot()

    def update_table(self, state: OptimizationState):
        """Actualiza la tabla con los parámetros de los 6 focos."""
        if state is None or not state.bulbs:
            return

        self.tree.delete(*self.tree.get_children())
        for i, b in enumerate(state.bulbs):
            self.tree.insert("", "end", values=(
                f"Foco {i+1}",
                f"({b.x:.2f}, {b.y:.2f})",
                f"{b.angle_deg:.1f}°",
                f"{b.power:.1f} W",
                f"{b.semi_major_axis:.2f}m × {b.semi_minor_axis:.2f}m"
            ))

    def _update_plot(self):
        """Redibuja las curvas de convergencia de costo y temperatura."""
        if not self.history_iterations:
            self.line_cost.set_data([], [])
            self.line_temp.set_data([], [])
            self.line_cov.set_data([], [])
            self.line_power.set_data([], [])
            self.canvas_plot.draw_idle()
            return

        iters = self.history_iterations
        self.line_cost.set_data(iters, self.history_cost)
        self.line_temp.set_data(iters, self.history_temp)
        self.line_cov.set_data(iters, self.history_coverage)
        self.line_power.set_data(iters, self.history_power)

        max_it = max(10, max(iters))
        for ax in (self.ax_cost_plot, self.ax_metrics, self.ax_temp):
            ax.set_xlim(0, max_it)

        # Eje Costo
        max_c = max(10.0, max(self.history_cost) * 1.08)
        min_c = max(0.0, min(self.history_cost) * 0.92)
        self.ax_cost_plot.set_ylim(min_c, max_c)

        # Eje Temperatura
        max_t = max(1.0, max(self.history_temp) * 1.08)
        self.ax_temp.set_ylim(0, max_t)

        # Eje Métricas
        max_y2 = max(100.0, max(self.history_power) * 1.08)
        try:
            if self.canvas_widget.winfo_exists():
                self.canvas_plot.draw_idle()
        except Exception:
            pass
