# 🔥 Optimización de Iluminación y Gasto de Luz con Temple Simulado (56 m² - 6 Focos Ovalados)

Sistema de Inteligencia Artificial para la **ubicación, orientación angular y potencia óptima de 6 focos de haz ovalado/elíptico** en una sala rectangular de **7.0 metros × 8.0 metros ($56.0\text{ m}^2$)**, utilizando el **Algoritmo de Temple Simulado (Simulated Annealing)** para escapar de mínimos locales y alcanzar el óptimo global de iluminación y mínimo costo eléctrico.

---

## 🎯 Formulación del Problema

### 1. Espacio Físico (56 m²)
- **Dimensiones**: $7.0\text{ m}$ (ancho) $\times 8.0\text{ m}$ (largo) $= 56.0\text{ m}^2$.
- **Malla de evaluación continua**: Grilla de $70 \times 80 = 5,600$ puntos evaluados de forma matricial vectorizada con `NumPy`.

### 2. Parámetros de los 6 Focos Ovalados
Cada foco $i \in \{1, \dots, 6\}$ se define por el vector continuo:
$$\mathbf{b}_i = (x_i, y_i, \theta_i, P_i)$$
- $(x_i, y_i) \in [0.25, 6.75] \times [0.25, 7.75]$: Posición continua en la sala.
- $\theta_i \in [0^\circ, 180^\circ]$: Ángulo de orientación del eje mayor ovalado.
- $P_i \in [10.0\text{W}, 100.0\text{W}]$: Potencia eléctrica consumida.

#### Ecuación del Haz Ovalado/Elíptico:
$$dx = x - x_i, \quad dy = y - y_i$$
$$x' = dx \cos\theta_i + dy \sin\theta_i, \quad y' = -dx \sin\theta_i + dy \cos\theta_i$$
$$d_{\text{elip}}^2 = \left(\frac{x'}{a(P_i)}\right)^2 + \left(\frac{y'}{b(P_i)}\right)^2$$
$$I_i(x, y) = \frac{I_0(P_i)}{1 + 0.75 \cdot d_{\text{elip}}^2} \cdot \exp(-0.35 \cdot d_{\text{elip}}^2)$$
$$I_{\text{total}}(x, y) = \sum_{i=1}^{6} I_i(x, y)$$

---

## 📉 Función de Costo Multiobjetivo a Minimizar

El algoritmo busca **MINIMIZAR** el costo global compuesto por:

$$\text{Costo Total } C(\mathbf{S}) = w_{\text{oscuridad}} \cdot \text{DéficitIluminación} + w_{\text{energía}} \cdot \text{GastoWatts} + w_{\text{irregularidad}} \cdot \text{NoUniformidad} + \text{DesperdicioExceso}$$

- **Déficit de Iluminación**: Penaliza áreas con menos de $300\text{ Lux}$.
- **Gasto de Energía**: Penaliza el consumo total de Watts $\sum_{i=1}^6 P_i$.
- **No-Uniformidad**: Penaliza sombras y contrastes bruscos.
- **Desperdicio**: Penaliza sobreiluminar excesivamente ($> 750\text{ Lux}$).

---

## 🌡️ Algoritmo de Temple Simulado (Simulated Annealing)

1. **Criterio de Aceptación Termodinámica de Boltzmann**:
   - En cada paso con temperatura $T$, se genera un candidato vecino y se calcula $\Delta E = C_{\text{candidato}} - C_{\text{actual}}$.
   - **Si $\Delta E < 0$ (Mejora)**: Siempre se acepta ($P = 1$).
   - **Si $\Delta E \ge 0$ (Empeora)**: Se acepta con probabilidad de Boltzmann:
     $$P(\text{aceptar}) = \exp\left(-\frac{\Delta E}{T}\right)$$
   - Permite a los focos **separarse y despegarse de amontonamientos**, superando las barreras de mínimos locales en la sala de 56 m².

2. **Esquema de Enfriamiento**:
   - Enfriamiento geométrico $T_{k+1} = \alpha T_k$ con $\alpha \in [0.95, 0.995]$.
   - Escalamiento adaptativo de la perturbación: pasos grandes de exploración a alta temperatura y micro-ajustes finos a baja temperatura.

---

## 🚀 Ejecución

```bash
cd "Algoritmo Genetico"
python main.py
```
