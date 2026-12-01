# Fundamentación matemática común {#sec-fund-comun}

> **Pendiente (equipo):** unificar con las redes de los módulos 2 y 3 (convolución, *softmax*, sigmoide del modelo de dos torres, normalización por lotes) y añadir la retropropagación con sus ecuaciones. Por ahora cada módulo aporta su parte; al unificar se dejará una sola definición de neurona, activaciones, retropropagación y optimizadores.

## Módulo 1: MLP, GRU y DeepAR

1. **Neurona artificial y capa afín.** Una capa densa transforma un vector de entrada $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$ mediante pesos $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, sesgo $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ y una función de activación no lineal $\phi$:
   $$\mathbf{h} = \phi(\mathbf{W}\mathbf{x} + \mathbf{b})$$
2. **Funciones de activación empleadas:**
   * **ReLU** (capas ocultas del MLP): $\text{ReLU}(z) = \max(0, z)$; no se satura para $z > 0$ y reduce el desvanecimiento del gradiente.
   * **Sigmoide** (compuertas de actualización y reinicio de la GRU): $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$; pondera el flujo de memoria.
   * **Tangente hiperbólica** (estado candidato de la GRU): $\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} \in (-1, 1)$; centra las representaciones recurrentes.
   * ***Softplus*** (cabeza cuantílica monótona del MLP y la GRU): $\text{softplus}(z) = \log(1 + e^{z}) > 0$; garantiza incrementos positivos entre cuantiles consecutivos.
3. **Retropropagación y optimización.** Dada una pérdida diferenciable $\mathcal{L}(\boldsymbol{\theta})$, los gradientes $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ se calculan con la regla de la cadena (retropropagación a través del tiempo en las redes recurrentes) y los pesos se actualizan con **AdamW** [@loshchilov2019], que desacopla el decaimiento de pesos ($\lambda$) de los momentos adaptativos de primer y segundo orden:
   $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^{\odot 2}, \quad \boldsymbol{\theta}_t = (1 - \eta\lambda)\boldsymbol{\theta}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
4. **Regularización y estabilidad.** Se combinan *dropout* [@srivastava2014], decaimiento de pesos, recorte de la norma del gradiente, reducción de la tasa de aprendizaje cuando la validación se estanca y parada temprana sobre la pérdida de validación.

> **Pendiente (equipo):** definir $\hat{\mathbf{m}}_t$ y $\hat{\mathbf{v}}_t$ (corrección de sesgo) y formular cada técnica de regularización.

## Módulo 3: red de dos torres {#sec-m3-fund-comun}

**Neurona artificial.** Una neurona recibe un vector $\mathbf x$, calcula una combinación lineal con sus pesos $\mathbf w$ y su sesgo $b$, y le aplica una función de activación $f$: $y = f(\mathbf w^\top \mathbf x + b)$. Una capa con $h$ neuronas es $\mathbf y = f(W\mathbf x + \mathbf b)$, con $W \in \mathbb R^{h \times n}$.

**Funciones de activación usadas.**

$$\mathrm{ReLU}(z) = \max(0, z), \quad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases} \qquad\qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)\,\bigl(1 - \sigma(z)\bigr).$$

ReLU va en la capa oculta de cada torre; la sigmoide convierte el puntaje $s$ en la probabilidad $\sigma(s)$ de la pérdida (@sec-m3-perdidas). Las capas de salida de las torres son lineales.

**Backpropagation.** Es la regla de la cadena aplicada desde la pérdida hacia atrás, capa por capa. En la torre del usuario, con $\mathbf z_1 = W_1 \mathbf x + \mathbf b_1$, $\mathbf a_1 = \mathrm{ReLU}(\mathbf z_1)$, $\mathbf u = W_2 \mathbf a_1 + \mathbf b_2$, $s = \mathbf u^\top \mathbf v$ y la pérdida BCE de un par $\mathcal L = -[y \ln \sigma(s) + (1-y) \ln(1 - \sigma(s))]$:

$$\frac{\partial \mathcal L}{\partial s} = \sigma(s) - y, \qquad \frac{\partial \mathcal L}{\partial \mathbf u} = (\sigma(s) - y)\,\mathbf v, \qquad \frac{\partial \mathcal L}{\partial W_2} = \frac{\partial \mathcal L}{\partial \mathbf u}\,\mathbf a_1^\top,$$

$$\frac{\partial \mathcal L}{\partial \mathbf z_1} = \left(W_2^\top \frac{\partial \mathcal L}{\partial \mathbf u}\right) \odot \mathrm{ReLU}'(\mathbf z_1), \qquad \frac{\partial \mathcal L}{\partial W_1} = \frac{\partial \mathcal L}{\partial \mathbf z_1}\,\mathbf x^\top .$$

La torre del destino es simétrica (con $\partial \mathcal L / \partial \mathbf v = (\sigma(s) - y)\,\mathbf u$), y el gradiente que llega a su entrada actualiza la fila del embedding del lugar correspondiente. Los gradientes se promedian sobre el lote. PyTorch los calcula automáticamente con `loss.backward()`.

**Optimizador Adam** [@kingma2015]. Con el gradiente $\mathbf g_t$ del paso $t$, Adam mantiene un promedio móvil del gradiente y de su cuadrado, corrige su sesgo inicial y da un paso de tamaño adaptado a cada parámetro:

$$\mathbf m_t = \beta_1 \mathbf m_{t-1} + (1 - \beta_1)\,\mathbf g_t, \quad \mathbf v_t = \beta_2 \mathbf v_{t-1} + (1 - \beta_2)\,\mathbf g_t^2, \quad \hat{\mathbf m}_t = \frac{\mathbf m_t}{1 - \beta_1^t}, \quad \hat{\mathbf v}_t = \frac{\mathbf v_t}{1 - \beta_2^t}, \quad \theta_t = \theta_{t-1} - \eta\,\frac{\hat{\mathbf m}_t}{\sqrt{\hat{\mathbf v}_t} + \epsilon}.$$

Usamos $\eta = 0{,}01$ y los valores por defecto de PyTorch, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ y $\epsilon = 10^{-8}$.

**Regularización.**

- **Penalización L2 / decaimiento de pesos.** Se suma $\lambda \lVert\theta\rVert^2$ a la pérdida, lo que equivale a una distribución previa normal sobre los parámetros (@sec-m3-perdidas). En la factorización se aplica por trío, a los vectores que intervienen ($\lambda$ entre 0,01 y 1). En la red se usa el `weight_decay` de Adam ($10^{-4}$), que suma $\lambda\theta$ al gradiente antes de calcular $\mathbf m_t$ y $\mathbf v_t$.
- **Parada temprana.** Después de cada época se mide la métrica en validación; si no mejora en 10 épocas seguidas, se detiene el entrenamiento y se recuperan los pesos de la mejor época. Las épocas así elegidas se fijan para el entrenamiento final (@fig-m3-curvas-aprendizaje-configuraciones).
