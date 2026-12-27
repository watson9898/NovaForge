# Currículo Progressivo de Matemática, Engenharia e Pós-Graduação (PhD)

Plano de ensino progressivo do **Ensino Fundamental ao Doutorado (PhD)** com fórmulas essenciais, métodos numéricos e protocolo obrigatório de validação cruzada (`verified_error_pct < 1%`).

## 1. Ensino Fundamental e Médio (Base Axiomática e Algébrica)
- **Aritmética, Frações e Proporções**:
  - Operações com frações: $\frac{a}{b} \pm \frac{c}{d} = \frac{ad \pm bc}{bd}$; razão e regra de três: $\frac{a}{b} = \frac{c}{d} \implies ad = bc$.
  - Variação percentual e juros: $\Delta\% = \frac{v_f - v_i}{v_i}\times 100\%$; juros compostos $M = C(1 + i)^t$.
  - Potenciação e radiciação: $a^m \cdot a^n = a^{m+n}$, $(a^m)^n = a^{mn}$, $a^{m/n} = \sqrt[n]{a^m}$ ($a>0$).
- **Álgebra Elementar e Funções**:
  - Equação quadrática $ax^2 + bx + c = 0$: $x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$, com discriminante $\Delta = b^2 - 4ac$.
  - Fatoração notável: $a^2 - b^2 = (a-b)(a+b)$; $(a\pm b)^2 = a^2 \pm 2ab + b^2$.
  - Logaritmos e exponenciais: $\log_b(xy) = \log_b x + \log_b y$, $\log_b(x^k) = k\log_b x$, mudança de base $\log_b x = \frac{\ln x}{\ln b}$.
- **Geometria Euclidiana, Analítica e Trigonometria**:
  - Distância no plano: $d = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}$; reta $y = mx + q$; circunferência $(x-x_0)^2 + (y-y_0)^2 = R^2$.
  - Identidades trigonométricas: $\sin^2\theta + \cos^2\theta = 1$, $\sin(\alpha\pm\beta) = \sin\alpha\cos\beta \pm \cos\alpha\sin\beta$, $\cos(2\theta)=\cos^2\theta-\sin^2\theta$.
  - Lei dos cossenos: $c^2 = a^2 + b^2 - 2ab\cos\gamma$; Lei dos senos: $\frac{a}{\sin A} = \frac{b}{\sin B} = \frac{c}{\sin C}$.
- **Matrizes Básicas, Combinatória e Probabilidade**:
  - Determinante $2\times 2$: $\det\begin{bmatrix}a&b\\c&d\end{bmatrix} = ad - bc$; produto matricial $(AB)_{ij} = \sum_k A_{ik}B_{kj}$.
  - Contagem: permutação $P_n = n!$, arranjo $A_{n,k} = \frac{n!}{(n-k)!}$, combinação $\binom{n}{k} = \frac{n!}{k!(n-k)!}$.
  - Probabilidade condicional e Bayes: $P(A|B) = \frac{P(A\cap B)}{P(B)} = \frac{P(B|A)P(A)}{P(B)}$.

## 2. Graduação em Engenharia: Cálculo I–IV e Cálculo Vetorial
- **Cálculo I e II (Limites, Derivadas, Integrais e Séries de Taylor)**:
  - Derivada: $f'(x) = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}$; regra de L'Hôpital para indeterminações $0/0$ ou $\infty/\infty$.
  - Integração por partes: $\int u\,dv = uv - \int v\,du$; Teorema Fundamental: $\int_a^b f(x)\,dx = F(b) - F(a)$.
  - Série de Taylor em torno de $x_0$:
    $$f(x) = \sum_{n=0}^{\infty}\frac{f^{(n)}(x_0)}{n!}(x-x_0)^n$$
    com resto de Lagrange $R_n(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$.
- **Cálculo III e IV (Multivariável e Cálculo Vetorial em $\mathbb{R}^3$)**:
  - Gradiente, Divergente e Rotacional:
    - $\nabla \phi = \left(\frac{\partial \phi}{\partial x}, \frac{\partial \phi}{\partial y}, \frac{\partial \phi}{\partial z}\right)$
    - $\nabla \cdot \mathbf{F} = \frac{\partial F_x}{\partial x} + \frac{\partial F_y}{\partial y} + \frac{\partial F_z}{\partial z}$
    - $\nabla \times \mathbf{F} = \det\begin{bmatrix}\mathbf{i}&\mathbf{j}&\mathbf{k}\\\partial_x&\partial_y&\partial_z\\F_x&F_y&F_z\end{bmatrix}$
  - **Teorema de Green** (plano): $\oint_{\partial D}(P\,dx + Q\,dy) = \iint_D \left(\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}\right)dA$.
  - **Teorema de Stokes** (superfície $\Sigma$): $\oint_{\partial\Sigma}\mathbf{F}\cdot d\mathbf{r} = \iint_\Sigma (\nabla \times \mathbf{F})\cdot d\mathbf{S}$.
  - **Teorema da Divergência / Gauss** (volume $V$): $\oiint_{\partial V}\mathbf{F}\cdot d\mathbf{S} = \iiint_V (\nabla \cdot \mathbf{F})\,dV$.

## 3. Álgebra Linear, EDOs/EDPs e Variáveis Complexas
- **Álgebra Linear e Condicionamento**:
  - Autovalores e autovetores: $A\mathbf{v} = \lambda \mathbf{v}$, obtidos via $\det(A - \lambda I) = 0$.
  - Decomposição em Valores Singulares (**SVD**): $A = U\Sigma V^\top$ para qualquer $A \in \mathbb{R}^{m\times n}$.
  - Número de condicionamento: $\kappa_2(A) = \|A\|_2\|A^{-1}\|_2 = \frac{\sigma_{\max}}{\sigma_{\min}}$ (se $\kappa \approx 10^k$, perdem-se $\sim k$ dígitos significativos).
- **EDOs e EDPs Clássicas da Física-Matemática**:
  - EDO linear de 2ª ordem $ay'' + by' + cy = 0$: equação característica $ar^2 + br + c = 0$.
  - **Equação do Calor** (parabólica): $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$.
  - **Equação da Onda** (hiperbólica): $\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u$.
  - **Equação de Laplace** (elíptica/estacionária): $\nabla^2 u = 0$.
- **Variáveis Complexas (Cauchy e Resíduos)**:
  - Condições de Cauchy-Riemann ($f(z)=u+jv$ analítica): $\frac{\partial u}{\partial x} = \frac{\partial v}{\partial y}$ e $\frac{\partial u}{\partial y} = -\frac{\partial v}{\partial x}$.
  - Fórmula Integral de Cauchy: $f(z_0) = \frac{1}{2\pi j}\oint_\gamma \frac{f(z)}{z-z_0}\,dz$.
  - **Teorema dos Resíduos**: $\oint_\gamma f(z)\,dz = 2\pi j \sum_k \mathrm{Res}(f, z_k)$, essencial para integrais reais e inversão de transformadas.

## 4. Fourier & FFT, Laplace & Bode, Transformada Z e Métodos Numéricos
- **Fourier & FFT**:
  - Transformada Contínua: $X(\omega) = \int_{-\infty}^{\infty} x(t)e^{-j\omega t}\,dt$; identidade de Parseval $\int |x(t)|^2 dt = \frac{1}{2\pi}\int |X(\omega)|^2 d\omega$.
  - **FFT** ($O(N\log N)$): $X[k] = \sum_{n=0}^{N-1}x[n]e^{-j\frac{2\pi}{N}kn}$; critério de Nyquist $f_s > 2f_{\max}$; resolução $\Delta f = f_s/N$.
- **Transformada de Laplace & Diagramas de Bode**:
  - Unilateral: $F(s) = \int_{0^-}^{\infty} f(t)e^{-st}\,dt$; estabilidade BIBO exige todos os polos no semiplano esquerdo ($\mathrm{Re}(p_i) < 0$).
  - Resposta em frequência ($s = j\omega$): magnitude $20\log_{10}|G(j\omega)|$ (dB) e fase $\angle G(j\omega)$; margens de ganho (GM) e de fase (PM).
- **Transformada Z & Controle Digital**:
  - Definição: $X(z) = \sum_{n=0}^{\infty} x[n]z^{-n}$; mapeamento $z = e^{sT_s}$; estabilidade discreta exige polos estritamente dentro do círculo unitário ($|z_i| < 1$).
- **Métodos Numéricos e Critério de Erro Relativo (`< 1%`)**:
  - **Newton-Raphson**: $x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}$ (convergência quadrática próximo à raiz simples).
  - **Regra de Simpson 1/3**: $\int_a^b f(x)\,dx \approx \frac{h}{3}\left[f(x_0) + 4\sum_{\text{ímpar}} f(x_i) + 2\sum_{\text{par}} f(x_i) + f(x_n)\right]$ (erro global $O(h^4)$).
  - **Runge-Kutta 4ª Ordem (RK4)**: passo $h$ com quatro inclinações $k_1, k_2, k_3, k_4$ e erro global $O(h^4)$.
  - Refinamento adaptativo: reduzir $h \to h/2$ até $\varepsilon_{\text{rel}} = \frac{|v_h - v_{h/2}|}{\max(|v_{h/2}|, 10^{-12})}\times 100\% < 1\%$.

## 5. Mestrado e Doutorado (PhD): Fronteira Matemática
- **Análise Funcional e Espaços de Hilbert ($\mathcal{H}$)**:
  - Espaço vetorial completo com produto interno $\langle x, y \rangle$ e norma $\|x\| = \sqrt{\langle x, x\rangle}$; Cauchy-Schwarz $|\langle x, y\rangle| \le \|x\|\|y\|$.
  - Projeção ortogonal em subespaços fechados e decomposição espectral de operadores autoadjuntos compactos ($Tx = \sum_n \lambda_n \langle x, e_n\rangle e_n$).
- **Otimização Convexa e Condições KKT**:
  - Problema $\min_x f_0(x)$ s.a. $f_i(x) \le 0$, $h_j(x) = 0$; Lagrangiano $\mathcal{L}(x,\lambda,\nu) = f_0(x) + \sum_i \lambda_i f_i(x) + \sum_j \nu_j h_j(x)$.
  - **KKT**: factibilidade primal e dual ($\lambda_i \ge 0$), folga complementar ($\lambda_i f_i(x^*) = 0$) e estacionariedade ($\nabla_x \mathcal{L}(x^*,\lambda^*,\nu^*) = 0$).
- **Processos Estocásticos e Filtro de Kalman**:
  - Dinâmica discreta: $x_k = F_k x_{k-1} + B_k u_k + w_k$, medição $z_k = H_k x_k + v_k$ ($w_k \sim \mathcal{N}(0,Q_k)$, $v_k \sim \mathcal{N}(0,R_k)$).
  - Ganho ótimo de Kalman: $K_k = P_{k|k-1}H_k^\top(H_k P_{k|k-1} H_k^\top + R_k)^{-1}$ e atualização $x_{k|k} = x_{k|k-1} + K_k(z_k - H_k x_{k|k-1})$.
- **Teoria da Informação, Aprendizado Estatístico e Tensores**:
  - Entropia de Shannon: $H(X) = -\sum_i p(x_i)\log_2 p(x_i)$; divergência KL: $D_{\mathrm{KL}}(P\|Q) = \sum_i P(i)\ln\frac{P(i)}{Q(i)} \ge 0$.
  - Limites de generalização (VC-dimensão / complexidade de Rademacher) e decomposições tensoriais (CP / Tucker) para redução de posto multidimensional.

## 6. Regra de Ouro do NovaForge (`math_sandbox.py`)
- **Protocolo de Verificação Cruzada Honesta (Sem Promessa Universal de `< 1%`)**:
  1. Formular a solução simbólica com **SymPy** (derivadas, integrais, Laplace, séries de Taylor) ou decomposição matricial/espectral com **NumPy/SciPy**.
  2. Quando houver avaliação numérica independente viável (quadratura SciPy, RK4 `h` vs `h/2`, Horner complexo, 30 dígitos SymPy, erro regressivo normalizado de Wilkinson), computar `verified_error_pct` real e marcar `precision_ok = verified_error_pct < 1.0`.
  3. **Honestidade Metrológica**: quando a operação for puramente simbólica (ex.: parâmetros livres `a`, `w`), retornar `verified_error_pct = None` e `verification_method = "symbolic_only"` (nunca fingir `0%`). Quando houver cancelamento numérico ou mal-condicionamento ($\kappa(A)$ alto), sinalizar explicitamente `precision_ok = False` e refinar a formulação.
