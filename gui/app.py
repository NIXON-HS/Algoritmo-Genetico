"""
==============================================================================
MÓDULO: app.py
PROPÓSITO: Ventana principal interactiva de la aplicación de Optimización de
           Iluminación y Gasto de Luz en sala de 56 m² (7x8) con 6 focos ovalados,
           utilizando el ALGORITMO DE TEMPLE SIMULADO (Simulated Annealing).
==============================================================================
"""

import time
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Optional, Generator

from logic.room_model import RoomModel, LightBulb
from logic.fitness import CostEvaluator, LightingMetrics
from logic.optimizer_state import OptimizationState, StateFactory
from logic.local_search import SimulatedAnnealingOptimizer
from gui.heatmap_view import HeatmapView
from gui.metrics_view import MetricsView


class App(tk.Tk):
    """
    Ventana principal interactiva con el Algoritmo de Temple Simulado (Simulated Annealing).
    """

    def __init__(self):
        super().__init__()
        self.title("Optimización de Iluminación (56 m²) - Temple Simulado (Simulated Annealing) | 6 Focos Ovalados")
        self.geometry("1480x930")
        self.minsize(1200, 780)
        self.configure(bg="#f1f5f9")

        # Modelo del entorno (Sala 7m x 8m = 56 m²)
        self.room = RoomModel(width=7.0, height=8.0, resolution=0.1)
        self.evaluator = CostEvaluator(
            room=self.room,
            target_lux=300.0,
            weight_darkness=0.55,
            weight_energy=0.30,
            weight_uniformity=0.15
        )

        self.current_state: OptimizationState = StateFactory.create_grid_preset_state(self.room, self.evaluator)
        self.best_state: OptimizationState = self.current_state.clone()

        # Variables de control de animación
        self.is_running = False
        self.is_paused = False
        self._after_id: Optional[str] = None
        self.active_generator: Optional[Generator] = None
        self.active_optimizer: Optional[SimulatedAnnealingOptimizer] = None
        self.animation_speed_ms = 40

        self.var_schedule = tk.StringVar(value="geometric")
        self.var_show_trails = tk.BooleanVar(value=True)

        self._setup_styles()
        self._build_ui()
        self._update_metrics_display()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_styles(self):
        """Configura los estilos visuales ttk."""
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background="#ffffff")
        style.configure("TLabelframe", background="#ffffff")
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"), background="#ffffff", foreground="#1e293b")

        style.configure("Treeview", background="#ffffff", foreground="#0f172a", fieldbackground="#ffffff", rowheight=22, font=("Segoe UI", 8))
        style.configure("Treeview.Heading", background="#f1f5f9", foreground="#1e293b", font=("Segoe UI", 8, "bold"))
        style.map("Treeview", background=[("selected", "#0284c7")], foreground=[("selected", "#ffffff")])

    def _build_ui(self):
        """Construye la interfaz gráfica."""
        main_container = tk.Frame(self, bg="#f1f5f9")
        main_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # =====================================================================
        # PANEL IZQUIERDO: Configuración, Temple Simulado y Métricas
        # =====================================================================
        self.sidebar_content = tk.Frame(main_container, bg="#ffffff", width=410, padx=16, pady=14, bd=1, relief=tk.SOLID, highlightbackground="#cbd5e1")
        self.sidebar_content.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        self.sidebar_content.pack_propagate(False)

        # 1. TÍTULO Y ENCABEZADO
        lbl_title = tk.Label(
            self.sidebar_content,
            text="Temple Simulado",
            bg="#ffffff",
            fg="#0f172a",
            font=("Segoe UI", 15, "bold")
        )
        lbl_title.pack(anchor=tk.W)

        lbl_sub = tk.Label(
            self.sidebar_content,
            text="Optimización de Iluminación y Gasto de Luz (56 m²)",
            bg="#ffffff",
            fg="#64748b",
            font=("Segoe UI", 9)
        )
        lbl_sub.pack(anchor=tk.W, pady=(0, 10))

        # 2. PARÁMETROS DEL TEMPLE SIMULADO
        group_algo = tk.LabelFrame(
            self.sidebar_content,
            text="1. Parámetros de Temple Simulado",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#1e293b",
            padx=10,
            pady=8,
            bd=1,
            relief=tk.SOLID
        )
        group_algo.pack(fill=tk.X, pady=(0, 10))

        # Selector de esquema
        rb_geom = tk.Radiobutton(
            group_algo,
            text="Enfriamiento Geométrico  [ T(k+1) = α · T(k) ]",
            variable=self.var_schedule,
            value="geometric",
            bg="#ffffff",
            fg="#0f172a",
            activebackground="#ffffff",
            font=("Segoe UI", 9, "bold")
        )
        rb_geom.pack(anchor=tk.W, pady=2)

        rb_reheat = tk.Radiobutton(
            group_algo,
            text="Recalentamiento Adaptativo  [ Reheating ]",
            variable=self.var_schedule,
            value="reheating",
            bg="#ffffff",
            fg="#0f172a",
            activebackground="#ffffff",
            font=("Segoe UI", 9, "bold")
        )
        rb_reheat.pack(anchor=tk.W, pady=2)

        self.lbl_algo_desc = tk.Label(
            group_algo,
            text="• Acepta estados con P = exp(-ΔE / T) para escapar de mínimos locales y separar focos.",
            bg="#f8fafc",
            fg="#475569",
            font=("Segoe UI", 8, "italic"),
            padx=6,
            pady=4,
            wraplength=360,
            justify=tk.LEFT
        )
        self.lbl_algo_desc.pack(fill=tk.X, pady=(4, 0))

        # 3. CONTROLES DE PASO A PASO Y PRESETS
        group_presets = tk.LabelFrame(
            self.sidebar_content,
            text="2. Controles de Paso a Paso y Presets",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#1e293b",
            padx=10,
            pady=8,
            bd=1,
            relief=tk.SOLID
        )
        group_presets.pack(fill=tk.X, pady=(0, 10))

        # Velocidad de animación
        f_speed = tk.Frame(group_presets, bg="#ffffff")
        f_speed.pack(fill=tk.X, pady=(2, 0))
        tk.Label(f_speed, text="Velocidad Animación:", font=("Segoe UI", 8), fg="#334155", bg="#ffffff").pack(side=tk.LEFT)
        self.lbl_speed_val = tk.Label(f_speed, text="40 ms (Media)", font=("Segoe UI", 8, "bold"), fg="#6366f1", bg="#ffffff")
        self.lbl_speed_val.pack(side=tk.RIGHT)
        self.scale_speed = ttk.Scale(group_presets, from_=10, to=300, value=40, command=self._on_speed_changed)
        self.scale_speed.pack(fill=tk.X, pady=(0, 6))

        # Checkbox estelas
        chk_trail = tk.Checkbutton(
            group_presets, text="Mostrar estela de trayectoria de los focos",
            variable=self.var_show_trails, font=("Segoe UI", 8),
            bg="#ffffff", activebackground="#ffffff", command=self._on_toggle_trails
        )
        chk_trail.pack(anchor=tk.W, pady=(0, 6))

        # Presets
        btn_box = tk.Frame(group_presets, bg="#ffffff")
        btn_box.pack(fill=tk.X)

        btn_grid = tk.Button(
            btn_box, text="📐 Cuadrícula 2x3", font=("Segoe UI", 9, "bold"),
            bg="#f1f5f9", fg="#1e293b", activebackground="#e2e8f0",
            relief=tk.SOLID, bd=1, padx=6, pady=4, cursor="hand2",
            command=self._set_grid_preset
        )
        btn_grid.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))

        btn_rand = tk.Button(
            btn_box, text="🎲 Aleatorio", font=("Segoe UI", 9, "bold"),
            bg="#f8fafc", fg="#475569", activebackground="#e2e8f0",
            relief=tk.SOLID, bd=1, padx=6, pady=4, cursor="hand2",
            command=self._set_random_preset
        )
        btn_rand.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))

        # 4. EJECUCIÓN DEL TEMPLE SIMULADO
        group_controls = tk.LabelFrame(
            self.sidebar_content,
            text="3. Ejecución del Temple Simulado",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#1e293b",
            padx=10,
            pady=8,
            bd=1,
            relief=tk.SOLID
        )
        group_controls.pack(fill=tk.X, pady=(0, 10))

        self.btn_run = tk.Button(
            group_controls,
            text="🔥 Iniciar Temple Simulado",
            font=("Segoe UI", 11, "bold"),
            bg="#ea580c",
            fg="#ffffff",
            activebackground="#c2410c",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            pady=8,
            cursor="hand2",
            command=self._toggle_run
        )
        self.btn_run.pack(fill=tk.X, pady=2)

        f_sub_btns = tk.Frame(group_controls, bg="#ffffff")
        f_sub_btns.pack(fill=tk.X, pady=2)

        self.btn_step = tk.Button(
            f_sub_btns, text="⏭ Paso a Paso", font=("Segoe UI", 9, "bold"),
            bg="#f1f5f9", fg="#1e293b", activebackground="#e2e8f0",
            relief=tk.SOLID, bd=1, pady=5, cursor="hand2",
            command=self._step_once
        )
        self.btn_step.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))

        self.btn_fast = tk.Button(
            f_sub_btns, text="⚡ Temple Rápido", font=("Segoe UI", 9, "bold"),
            bg="#f8fafc", fg="#e11d48", activebackground="#fee2e2",
            relief=tk.SOLID, bd=1, pady=5, cursor="hand2",
            command=self._run_instant
        )
        self.btn_fast.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))

        # 5. INSPECTOR DETALLADO DEL PASO ACTUAL (BOLTZMANN Y TEMPERATURA)
        group_step_inspect = tk.LabelFrame(
            self.sidebar_content,
            text="4. Inspector de Paso a Paso",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#1e293b",
            padx=10,
            pady=8,
            bd=1,
            relief=tk.SOLID
        )
        group_step_inspect.pack(fill=tk.X, pady=(0, 10))

        self.lbl_inspect_active = tk.Label(
            group_step_inspect,
            text="Estado: En espera",
            font=("Segoe UI", 9, "bold"),
            bg="#f8fafc",
            fg="#0284c7",
            padx=6,
            pady=4,
            anchor="w"
        )
        self.lbl_inspect_active.pack(fill=tk.X, pady=(0, 3))

        self.lbl_inspect_temp = tk.Label(
            group_step_inspect,
            text="Temperatura Actual (T): T₀ = 40.0",
            font=("Segoe UI", 8, "bold"),
            bg="#ffffff",
            fg="#ea580c",
            anchor="w"
        )
        self.lbl_inspect_temp.pack(fill=tk.X, pady=1)

        self.lbl_inspect_details = tk.Label(
            group_step_inspect,
            text="Presione 'Iniciar' o 'Paso a Paso' para observar la dinámica de Boltzmann.",
            font=("Segoe UI", 8),
            bg="#ffffff",
            fg="#475569",
            wraplength=360,
            justify=tk.LEFT
        )
        self.lbl_inspect_details.pack(fill=tk.X, pady=2)

        # 6. MÉTRICAS DE EVALUACIÓN
        group_metrics = tk.LabelFrame(
            self.sidebar_content,
            text="5. Métricas de Evaluación",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#1e293b",
            padx=10,
            pady=8,
            bd=1,
            relief=tk.SOLID
        )
        group_metrics.pack(fill=tk.X, pady=(0, 10))

        metrics_grid = tk.Frame(group_metrics, bg="#ffffff")
        metrics_grid.pack(fill=tk.X, pady=(0, 4))

        self._create_metric_card(metrics_grid, "Cobertura Útil", "0.0%", 0, 0, "#16a34a")
        self._create_metric_card(metrics_grid, "Gasto Watts", "0 W", 0, 1, "#0284c7")
        self._create_metric_card(metrics_grid, "Costo Total C(S)", "0.0", 0, 2, "#e11d48")

        self.lbl_metric_lux = self._create_metric_row(group_metrics, "Iluminancia Promedio:", "-")
        self.lbl_metric_cost_day = self._create_metric_row(group_metrics, "Costo Estimado Diario:", "-")
        self.lbl_metric_escapes = self._create_metric_row(group_metrics, "Escapes de Boltzmann:", "0")
        self.lbl_metric_steps = self._create_metric_row(group_metrics, "Iteración / Temperatura:", "-")

        # =====================================================================
        # PANEL DERECHO: Mapa de Calor 2D (56 m²) y Gráfica de Temple
        # =====================================================================
        right_panel = tk.Frame(main_container, bg="#ffffff", bd=1, relief=tk.SOLID, highlightbackground="#cbd5e1")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        right_header = tk.Frame(right_panel, bg="#ffffff", padx=12, pady=8, bd=1, relief=tk.FLAT)
        right_header.pack(fill=tk.X)

        lbl_room_title = tk.Label(
            right_header,
            text="Plano de la Sala (7.0m × 8.0m = 56.0 m²)",
            font=("Segoe UI", 13, "bold"),
            bg="#ffffff",
            fg="#0f172a"
        )
        lbl_room_title.pack(side=tk.LEFT)

        legend_frame = tk.Frame(right_header, bg="#ffffff")
        legend_frame.pack(side=tk.RIGHT, padx=4)

        self._create_legend_item(legend_frame, "#dcfce7", "#16a34a", "▶ Mejora (P=100%)")
        self._create_legend_item(legend_frame, "#fef3c7", "#d97706", "⚡ Escape Boltzmann")
        self._create_legend_item(legend_frame, "#fee2e2", "#e11d48", "✗ Descarte")
        self._create_legend_item(legend_frame, "#e0f2fe", "#0284c7", "Estela Trail")

        content_split = tk.Frame(right_panel, bg="#ffffff")
        content_split.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        content_split.columnconfigure(0, weight=1, minsize=460)
        content_split.columnconfigure(1, weight=1, minsize=440)
        content_split.rowconfigure(0, weight=1)

        # Heatmap 2D
        self.heatmap_view = HeatmapView(
            parent=content_split,
            room=self.room,
            on_bulb_moved=self._on_user_moved_bulb
        )
        self.heatmap_view.grid(row=0, column=0, sticky="nsew", padx=(0, 4), pady=0)

        # Métricas y Curva de Temple
        self.metrics_view = MetricsView(parent=content_split)
        self.metrics_view.grid(row=0, column=1, sticky="nsew", padx=(4, 0), pady=0)

        # Barra de estado inferior
        self.status_bar = tk.Frame(self, bg="#ffffff", height=26, bd=1, relief=tk.SOLID, highlightbackground="#cbd5e1")
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_status = tk.Label(
            self.status_bar,
            text="Listo. Presione 'Iniciar Temple Simulado' para optimizar la ubicación y gasto de los 6 focos.",
            bg="#ffffff", fg="#475569", font=("Segoe UI", 8)
        )
        self.lbl_status.pack(side=tk.LEFT, padx=12, pady=2)

        self.lbl_stats = tk.Label(
            self.status_bar,
            text="Iteración: 0 | Temp: 40.0 | Estado: Detenido",
            bg="#ffffff", fg="#ea580c", font=("Segoe UI", 8, "bold")
        )
        self.lbl_stats.pack(side=tk.RIGHT, padx=12, pady=2)

        self._update_all_views()

    def _create_metric_card(self, parent, label: str, value: str, row: int, col: int, color: str):
        card = tk.Frame(parent, bg="#f8fafc", bd=1, relief=tk.SOLID, padx=6, pady=5, highlightbackground="#e2e8f0")
        card.grid(row=row, column=col, sticky="nsew", padx=2, pady=2)
        parent.grid_columnconfigure(col, weight=1)

        lbl_val = tk.Label(card, text=value, font=("Segoe UI", 12, "bold"), fg=color, bg="#f8fafc")
        lbl_val.pack(fill=tk.X, expand=True)
        lbl_text = tk.Label(card, text=label, font=("Segoe UI", 7), fg="#64748b", bg="#f8fafc")
        lbl_text.pack(fill=tk.X, expand=True)

        if "Cobertura" in label:
            self.lbl_card_cov = lbl_val
        elif "Watts" in label:
            self.lbl_card_watts = lbl_val
        elif "Costo" in label:
            self.lbl_card_cost = lbl_val

    def _create_metric_row(self, parent, label_text: str, default_val: str) -> tk.Label:
        row = tk.Frame(parent, bg="#ffffff")
        row.pack(fill=tk.X, pady=2)

        lbl_title = tk.Label(row, text=label_text, font=("Segoe UI", 8), fg="#475569", bg="#ffffff")
        lbl_title.pack(side=tk.LEFT)

        lbl_val = tk.Label(row, text=default_val, font=("Segoe UI", 8, "bold"), fg="#0f172a", bg="#ffffff")
        lbl_val.pack(side=tk.RIGHT)
        return lbl_val

    def _create_legend_item(self, parent, bg_color: str, fg_color: str, text: str):
        chip = tk.Frame(parent, bg=bg_color, padx=6, pady=2, bd=1, relief=tk.SOLID, highlightbackground=fg_color)
        chip.pack(side=tk.LEFT, padx=3)
        tk.Label(chip, text=text, font=("Segoe UI", 8, "bold"), fg=fg_color, bg=bg_color).pack()

    def _on_speed_changed(self, _=None):
        val = int(self.scale_speed.get())
        self.animation_speed_ms = val
        if val <= 25:
            speed_text = f"{val} ms (Rápida)"
        elif val <= 75:
            speed_text = f"{val} ms (Media)"
        else:
            speed_text = f"{val} ms (Lenta)"
        self.lbl_speed_val.config(text=speed_text)

    def _on_toggle_trails(self):
        self.heatmap_view.show_trajectories = self.var_show_trails.get()
        self.heatmap_view.update_view(self.current_state, self.evaluator.target_lux)

    def _on_user_moved_bulb(self, bulbs: list):
        self.current_state.bulbs = bulbs
        self.current_state.metrics = self.evaluator.evaluate_cost(self.current_state.bulbs)
        self.best_state = self.current_state.clone()
        self._update_metrics_display()
        self.metrics_view.update_table(self.current_state)
        self.lbl_status.config(text="Foco reubicado manualmente. Presione Iniciar Temple para optimizar desde este punto.")

    def _set_grid_preset(self):
        self._stop_running()
        self.current_state = StateFactory.create_grid_preset_state(self.room, self.evaluator)
        self.best_state = self.current_state.clone()
        self.heatmap_view.reset_trajectories()
        self.metrics_view.reset_history()
        self.lbl_inspect_active.config(text="Foco en Acción: Ninguno (Cuadrícula 2x3)", fg="#0284c7")
        self.lbl_inspect_details.config(text="Configuración simétrica inicial aplicada.")
        self._update_all_views()
        self.lbl_status.config(text="Configuración inicial en cuadrícula de 2x3 aplicada.")

    def _set_random_preset(self):
        self._stop_running()
        self.current_state = StateFactory.create_random_state(self.room, self.evaluator)
        self.best_state = self.current_state.clone()
        self.heatmap_view.reset_trajectories()
        self.metrics_view.reset_history()
        self.lbl_inspect_active.config(text="Foco en Acción: Ninguno (Aleatorio)", fg="#0284c7")
        self.lbl_inspect_details.config(text="Distribución inicial aleatoria generada.")
        self._update_all_views()
        self.lbl_status.config(text="Configuración inicial aleatoria generada.")

    def _update_all_views(self):
        target_lux = self.evaluator.target_lux
        self.heatmap_view.update_view(self.current_state, target_lux)
        self.metrics_view.update_table(self.current_state)
        self._update_metrics_display()

    def _update_metrics_display(self):
        if self.current_state is None or self.current_state.metrics is None:
            return

        m: LightingMetrics = self.current_state.metrics
        self.lbl_card_cov.config(text=f"{m.coverage_pct:.1f}%")
        self.lbl_card_watts.config(text=f"{m.total_power_watts:.0f} W")
        self.lbl_card_cost.config(text=f"{m.total_cost:.2f}")

        self.lbl_metric_lux.config(text=f"{m.avg_lux:.0f} Lux (min: {m.min_lux:.0f}, max: {m.max_lux:.0f})")
        self.lbl_metric_cost_day.config(text=f"${m.estimated_kwh_cost_day:.2f} / día")

    def _toggle_run(self):
        if self.is_running:
            self._pause_running()
        else:
            self._start_running()

    def _start_running(self):
        self.is_running = True
        self.is_paused = False
        self.btn_run.config(text="⏸ Pausar Temple", bg="#d97706", activebackground="#b45309")

        if self.active_generator is None:
            self.metrics_view.reset_history()
            self._init_optimizer()

        self.lbl_status.config(text="Ejecutando Temple Simulado paso a paso...")
        self._schedule_next_step()

    def _pause_running(self):
        self.is_running = False
        self.is_paused = True
        self.btn_run.config(text="🔥 Reanudar Temple", bg="#ea580c", activebackground="#c2410c")
        self.lbl_status.config(text="Temple Simulado pausado.")

    def _stop_running(self):
        self.is_running = False
        self.is_paused = False
        if self._after_id:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.active_optimizer:
            self.active_optimizer.stop()
        self.active_generator = None
        self.active_optimizer = None
        if self.winfo_exists():
            self.btn_run.config(text="🔥 Iniciar Temple Simulado", bg="#ea580c", activebackground="#c2410c")

    def _on_close(self):
        """Cierre seguro y limpio de la aplicación sin errores de callbacks."""
        self._stop_running()
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        self.destroy()

    def _init_optimizer(self):
        schedule = self.var_schedule.get()

        self.active_optimizer = SimulatedAnnealingOptimizer(
            room=self.room,
            evaluator=self.evaluator,
            initial_temp=40.0,
            cooling_rate=0.980,
            min_temp=0.05,
            step_pos=0.45,
            step_angle=20.0,
            step_power=6.0,
            max_iterations=300,
            schedule_type=schedule
        )

        self.active_generator = self.active_optimizer.run_generator(self.current_state)

    def _schedule_next_step(self):
        if not self.is_running or not self.winfo_exists():
            return

        has_more = self._step_once()
        if has_more and self.is_running and self.winfo_exists():
            self._after_id = self.after(self.animation_speed_ms, self._schedule_next_step)
        else:
            self._stop_running()
            if self.winfo_exists():
                self.lbl_status.config(text="Temple Simulado finalizado en la solución óptima.")

    def _step_once(self) -> bool:
        if self.active_generator is None:
            self._init_optimizer()

        try:
            iteration, curr_state, best_state, log_msg, info = next(self.active_generator)
            self.current_state = curr_state
            self.best_state = best_state

            temp = info.get("temperature", 0.0)
            active_indices = info.get("modified_indices", [])
            action_type = info.get("action_type", "normal")
            details = info.get("step_details", "")
            prob = info.get("boltzmann_prob", 0.0)
            worse_acc = info.get("worse_accepted", 0)

            # Actualizar inspector de paso
            self.lbl_inspect_temp.config(text=f"Temperatura Actual (T): {temp:.2f}  |  P(Boltzmann): {prob*100:.1f}%")

            if active_indices:
                focos_str = ", ".join([f"Foco {idx+1}" for idx in active_indices])
                if action_type == "descenso":
                    self.lbl_inspect_active.config(text=f"▶ {focos_str} (¡Mejora Aceptada! P=100%)", fg="#16a34a")
                elif action_type == "escape_boltzmann":
                    self.lbl_inspect_active.config(text=f"⚡ {focos_str} (¡Escape Boltzmann Aceptado!)", fg="#d97706")
                elif action_type == "descarte":
                    self.lbl_inspect_active.config(text=f"✗ {focos_str} (Descartado: P={prob*100:.1f}%)", fg="#e11d48")
                else:
                    self.lbl_inspect_active.config(text=f"🔍 {focos_str} (Evaluando)", fg="#0284c7")
            else:
                self.lbl_inspect_active.config(text="Temple en progreso...", fg="#0284c7")

            self.lbl_inspect_details.config(text=details)

            # Actualizar vistas
            self.metrics_view.record_step(iteration, self.current_state, temperature=temp)
            self.heatmap_view.update_view(
                self.current_state,
                self.evaluator.target_lux,
                active_indices=active_indices,
                action_type=action_type
            )
            self._update_metrics_display()

            self.lbl_metric_escapes.config(text=f"{worse_acc} escapes")
            self.lbl_metric_steps.config(text=f"Paso {iteration} (T = {temp:.2f})")
            self.lbl_status.config(text=log_msg)
            self.lbl_stats.config(
                text=f"Iteración: {iteration} | Temp: {temp:.2f} | Costo: {self.current_state.cost:.2f} pts"
            )
            return True
        except StopIteration:
            self.active_generator = None
            return False

    def _run_instant(self):
        self._stop_running()
        self._init_optimizer()
        self.lbl_status.config(text="Calculando Temple Simulado hacia el óptimo global...")
        self.update()

        t0 = time.time()
        last_state = self.current_state
        last_iter = 0
        last_temp = 0.0

        for iteration, curr_state, best_state, log_msg, info in self.active_generator:
            last_state = best_state
            last_iter = iteration
            last_temp = info.get("temperature", 0.0)
            self.metrics_view.record_step(iteration, curr_state, temperature=last_temp)

        elapsed = time.time() - t0
        self.current_state = last_state
        self.best_state = last_state

        self.heatmap_view.update_view(self.current_state, self.evaluator.target_lux)
        self.metrics_view.update_table(self.current_state)
        self._update_metrics_display()

        m = self.current_state.metrics
        self.lbl_inspect_active.config(text="Temple Simulado Finalizado", fg="#16a34a")
        self.lbl_inspect_details.config(text=f"Óptimo global alcanzado en {elapsed:.2f}s.")
        self.lbl_metric_steps.config(text=f"Paso {last_iter} ({elapsed:.2f}s)")
        self.lbl_status.config(
            text=f"Temple completado en {elapsed:.2f}s ({last_iter} pasos). Costo Mínimo: {m.total_cost:.2f} pts | Cobertura: {m.coverage_pct:.1f}% | Potencia: {m.total_power_watts:.0f}W"
        )
        self.lbl_stats.config(text=f"Iteración: {last_iter} | Estado: Óptimo Alcanzado ({elapsed:.2f}s)")
