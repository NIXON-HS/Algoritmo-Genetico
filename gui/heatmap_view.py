"""
==============================================================================
MÓDULO: heatmap_view.py
PROPÓSITO: Vista 2D interactiva con Matplotlib + Tkinter para la sala de 56 m²
           (7m x 8m) con mapa de calor, visualización paso a paso de focos activos,
           flechas de desplazamiento, estelas de trayectoria y haces ovalados.
==============================================================================
"""

import math
import tkinter as tk
from tkinter import ttk
from typing import List, Optional, Callable, Dict, Tuple
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, FancyArrowPatch
import matplotlib.patheffects as pe

from logic.room_model import RoomModel, LightBulb
from logic.fitness import CostEvaluator, LightingMetrics
from logic.optimizer_state import OptimizationState


class HeatmapView(ttk.Frame):
    """
    Componente visual que dibuja el plano 2D de la sala (7x8m) con mapa de calor
    de iluminación, haces elípticos, resaltado de focos activos y flechas de movimiento.
    """

    def __init__(
        self,
        parent: tk.Widget,
        room: RoomModel,
        on_bulb_moved: Optional[Callable[[List[LightBulb]], None]] = None,
        **kwargs
    ):
        super().__init__(parent, **kwargs)
        self.room = room
        self.on_bulb_moved = on_bulb_moved

        self.current_state: Optional[OptimizationState] = None
        self.selected_bulb_idx: Optional[int] = None
        self.target_lux: float = 300.0

        # Historial de trayectorias de cada foco para dibujar estelas
        self.bulb_trajectories: Dict[int, List[Tuple[float, float]]] = {i: [] for i in range(6)}
        self.show_trajectories: bool = True

        self._setup_figure()
        self._bind_mouse_events()

    def reset_trajectories(self):
        """Limpia el historial de trayectorias de los focos."""
        self.bulb_trajectories = {i: [] for i in range(6)}

    def _setup_figure(self):
        """Configura la figura y ejes de Matplotlib."""
        self.fig, self.ax = plt.subplots(figsize=(6.0, 6.2), dpi=100, facecolor="#ffffff")
        self.fig.subplots_adjust(left=0.08, right=0.92, top=0.94, bottom=0.08)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self._init_plot()

    def _init_plot(self):
        """Inicializa los elementos gráficos base."""
        self.ax.clear()
        self.ax.set_facecolor("#0f172a")

        # Límites de la sala: 7m x 8m
        self.ax.set_xlim(-0.25, self.room.width + 0.25)
        self.ax.set_ylim(-0.25, self.room.height + 0.25)
        self.ax.set_aspect("equal")

        # Título y etiquetas
        self.ax.set_title(
            f"Plano de la Sala: {self.room.width:.0f}m × {self.room.height:.0f}m ({self.room.area:.0f} m²)",
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
            pad=8
        )
        self.ax.set_xlabel("Ancho de la sala (metros)", fontsize=9, color="#475569")
        self.ax.set_ylabel("Largo de la sala (metros)", fontsize=9, color="#475569")
        self.ax.tick_params(colors="#64748b", labelsize=8)

        self.ax.grid(True, linestyle=":", alpha=0.35, color="#64748b")

        # Borde de paredes (7m x 8m)
        rect = plt.Rectangle(
            (0, 0), self.room.width, self.room.height,
            fill=False, edgecolor="#0284c7", linewidth=2.5, linestyle="-",
            zorder=3
        )
        self.ax.add_patch(rect)

        # Imagen base del mapa de calor de lux
        init_lux = np.zeros_like(self.room.grid_x)
        self.im = self.ax.imshow(
            init_lux,
            origin="lower",
            extent=[0, self.room.width, 0, self.room.height],
            cmap="inferno",
            vmin=0,
            vmax=700,
            alpha=0.92,
            interpolation="bilinear",
            zorder=1
        )

        # Barra de color
        self.cbar = self.fig.colorbar(self.im, ax=self.ax, fraction=0.046, pad=0.035)
        self.cbar.set_label("Iluminancia (Lux)", color="#0f172a", fontsize=9, weight="bold")
        self.cbar.ax.yaxis.set_tick_params(color="#475569")
        plt.setp(plt.getp(self.cbar.ax.axes, 'yticklabels'), color="#475569", size=8)

        self.dynamic_artists = []
        self.canvas.draw_idle()

    def update_view(
        self,
        state: OptimizationState,
        target_lux: float = 300.0,
        active_indices: Optional[List[int]] = None,
        action_type: str = "normal"
    ):
        """
        Actualiza el mapa de calor y resalta visualmente el paso a paso de los focos.

        Parámetros:
            state: Configuración actual de los 6 focos.
            target_lux: Nivel lux deseado (300 Lux).
            active_indices: Lista de índices de los focos que fueron alterados en este paso.
            action_type: Tipo de acción ('descenso', 'descarte', 'sin_mejora', 'normal').
        """
        self.current_state = state
        self.target_lux = target_lux

        if state is None or not state.bulbs:
            return

        if active_indices is None:
            active_indices = getattr(state, "modified_indices", [])

        # Actualizar historial de trayectorias
        for i, bulb in enumerate(state.bulbs):
            pts = self.bulb_trajectories.setdefault(i, [])
            if not pts or math.hypot(pts[-1][0] - bulb.x, pts[-1][1] - bulb.y) > 0.05:
                pts.append((bulb.x, bulb.y))
                if len(pts) > 25:
                    pts.pop(0)

        # 1. Calcular campo de luz matricial
        lux_field = self.room.compute_light_field(state.bulbs)

        # 2. Actualizar imagen
        self.im.set_data(lux_field)
        max_val = max(550, float(np.max(lux_field)))
        self.im.set_clim(vmin=0, vmax=max_val)

        # 3. Limpiar artistas dinámicos previos, textos y colecciones de contorno
        while len(self.ax.texts) > 0:
            try:
                self.ax.texts[0].remove()
            except Exception:
                break

        for artist in self.dynamic_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self.dynamic_artists.clear()

        while len(self.ax.collections) > 0:
            try:
                self.ax.collections[0].remove()
            except Exception:
                break

        # 4. Dibujar isolínea limpia de cobertura (≥ target_lux)
        try:
            contours = self.ax.contour(
                self.room.grid_x, self.room.grid_y, lux_field,
                levels=[self.target_lux],
                colors=["#22c55e"],
                linewidths=[1.8],
                linestyles=["--"],
                zorder=4
            )
            for col in contours.collections:
                self.dynamic_artists.append(col)
        except Exception:
            pass

        # 5. Dibujar estelas de trayectoria histórica (Trail)
        if self.show_trajectories:
            for i, pts in self.bulb_trajectories.items():
                if len(pts) > 1:
                    xs, ys = zip(*pts)
                    line_trail = self.ax.plot(
                        xs, ys, color="#38bdf8", alpha=0.35, linewidth=1.2, linestyle="-.", zorder=4
                    )[0]
                    self.dynamic_artists.append(line_trail)

        # 6. Dibujar cada uno de los 6 focos con efectos de paso a paso
        prev_positions = getattr(state, "previous_positions", [])

        for i, bulb in enumerate(state.bulbs):
            is_active = (i in active_indices)
            is_user_selected = (i == self.selected_bulb_idx)

            # Color temático del foco según el estado
            if is_active:
                if action_type == "descenso":
                    highlight_color = "#22c55e"  # Verde brillante: mejora / descenso de costo
                elif action_type == "descarte":
                    highlight_color = "#f43f5e"  # Rojo: incremento de costo descartado
                else:
                    highlight_color = "#38bdf8"  # Cyan: explorado
            elif is_user_selected:
                highlight_color = "#a855f7"      # Morado: seleccionado con mouse
            else:
                highlight_color = "#fbbf24"      # Ámbar estándar

            # Elipse del haz ovalado (semiejes a y b)
            beam_alpha = 0.28 if is_active else 0.16
            beam_line = "-" if is_active else ":"
            beam_ellipse = Ellipse(
                xy=(bulb.x, bulb.y),
                width=bulb.semi_major_axis * 2.0,
                height=bulb.semi_minor_axis * 2.0,
                angle=bulb.angle_deg,
                facecolor="#fef08a",
                edgecolor=highlight_color,
                alpha=beam_alpha,
                linewidth=1.8 if is_active else 1.1,
                linestyle=beam_line,
                zorder=5
            )
            self.ax.add_patch(beam_ellipse)
            self.dynamic_artists.append(beam_ellipse)

            # Eje direccional del haz ovalado
            rad = math.radians(bulb.angle_deg)
            dx = math.cos(rad) * (bulb.semi_major_axis * 0.82)
            dy = math.sin(rad) * (bulb.semi_major_axis * 0.82)
            dir_line = self.ax.plot(
                [bulb.x - dx, bulb.x + dx],
                [bulb.y - dy, bulb.y + dy],
                color=highlight_color,
                linewidth=2.0 if is_active else 1.3,
                linestyle=":",
                zorder=6
            )[0]
            self.dynamic_artists.append(dir_line)

            # Flecha de desplazamiento (Vector de movimiento desde paso anterior)
            if is_active and prev_positions and i < len(prev_positions):
                px, py = prev_positions[i]
                move_dist = math.hypot(bulb.x - px, bulb.y - py)
                if move_dist > 0.08:
                    arrow = FancyArrowPatch(
                        (px, py), (bulb.x, bulb.y),
                        arrowstyle="-|>",
                        color="#22c55e" if action_type == "descenso" else "#f43f5e",
                        mutation_scale=14,
                        linewidth=2.2,
                        zorder=8
                    )
                    self.ax.add_patch(arrow)
                    self.dynamic_artists.append(arrow)

            # Anillo de pulso/resaltado para el foco activo
            if is_active:
                pulse_ring = Circle(
                    (bulb.x, bulb.y), radius=0.32,
                    facecolor="none", edgecolor=highlight_color,
                    linewidth=2.2, linestyle="--", zorder=7
                )
                self.ax.add_patch(pulse_ring)
                self.dynamic_artists.append(pulse_ring)

            # Glow exterior del foco
            glow_radius = 0.22 if is_active else 0.18
            glow = Circle(
                (bulb.x, bulb.y), radius=glow_radius,
                facecolor=highlight_color, alpha=0.45 if is_active else 0.30, zorder=7
            )
            self.ax.add_patch(glow)
            self.dynamic_artists.append(glow)

            # Núcleo del foco
            core = Circle(
                (bulb.x, bulb.y), radius=0.10,
                facecolor="#ffffff", edgecolor="#0f172a", linewidth=1.5, zorder=8
            )
            self.ax.add_patch(core)
            self.dynamic_artists.append(core)

            # Etiqueta con caja nítida (Badge)
            badge_prefix = "▶ " if is_active else ""
            label_text = f"{badge_prefix}F{i+1}: {bulb.power:.0f}W | {bulb.angle_deg:.0f}°"
            txt = self.ax.text(
                bulb.x, bulb.y + 0.30,
                label_text,
                color="#ffffff" if is_active else "#f8fafc",
                fontsize=7.8 if is_active else 7.2,
                weight="bold",
                ha="center",
                va="bottom",
                zorder=9,
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="#0f172a" if not is_active else "#1e293b",
                    edgecolor=highlight_color,
                    linewidth=1.2 if is_active else 0.8,
                    alpha=0.88
                )
            )
            self.dynamic_artists.append(txt)

        try:
            if self.canvas_widget.winfo_exists():
                self.canvas.draw_idle()
        except Exception:
            pass

    def _bind_mouse_events(self):
        """Permite mover focos con el ratón."""
        self.canvas.mpl_connect("button_press_event", self._on_mouse_down)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_drag)
        self.canvas.mpl_connect("button_release_event", self._on_mouse_up)

    def _on_mouse_down(self, event):
        if event.xdata is None or event.ydata is None or self.current_state is None:
            return

        min_dist = 0.55
        selected = None
        for i, bulb in enumerate(self.current_state.bulbs):
            dist = math.hypot(bulb.x - event.xdata, bulb.y - event.ydata)
            if dist < min_dist:
                min_dist = dist
                selected = i

        self.selected_bulb_idx = selected
        if selected is not None:
            self.update_view(self.current_state, self.target_lux, active_indices=[selected])

    def _on_mouse_drag(self, event):
        if self.selected_bulb_idx is None or event.xdata is None or event.ydata is None:
            return
        if self.current_state is None:
            return

        bulb = self.current_state.bulbs[self.selected_bulb_idx]
        bulb.x = max(0.25, min(self.room.width - 0.25, float(event.xdata)))
        bulb.y = max(0.25, min(self.room.height - 0.25, float(event.ydata)))

        self.update_view(self.current_state, self.target_lux, active_indices=[self.selected_bulb_idx])

    def _on_mouse_up(self, event):
        if self.selected_bulb_idx is not None and self.current_state is not None:
            if self.on_bulb_moved:
                self.on_bulb_moved(self.current_state.bulbs)
        self.selected_bulb_idx = None
