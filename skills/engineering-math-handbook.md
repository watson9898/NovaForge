# Manual Compacto de Matemática da Engenharia

Formulário denso e preciso de Cálculo, Álgebra Linear, Fourier/FFT, Laplace, Transformada Z, Otimização e Probabilidade.

## 1. Cálculo Diferencial, Integral, Séries e EDOs
- **Regras de Derivação**:
  - Produto: $(fg)' = f'g + fg'$
  - Quociente: $(f/g)' = \frac{f'g - fg'}{g^2}$
  - Cadeia: $\frac{d}{dx}f(g(x)) = f'(g(x))g'(x)$
- **Integração**:
  - Por partes: $\int u\,dv = uv - \int v\,du$
  - Teorema Fundamental: $\int_a^b f(x)\,dx = F(b) - F(a)$
- **Série de Taylor em $x_0$**:
  $$f(x) = \sum_{n=0}^{\infty} \frac{f^{(n)}(x_0)}{n!}(x - x_0)^n$$
  - $e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots$
  - $\sin x = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \cdots$ | $\cos x = 1 - \frac{x^2}{2!} + \frac{x^4}{4!} - \cdots$
  - $\frac{1}{1-x} = \sum_{n=0}^\infty x^n$ ($|x|<1$)
- **EDOs — Método de Runge-Kutta de 4ª Ordem (RK4)**:
  - Para $\dot{y} = f(t,y)$ com passo $h$:
    - $k_1 = f(t_n, y_n)$
    - $k_2 = f(t_n + \tfrac{h}{2}, y_n + \tfrac{h}{2}k_1)$
    - $k_3 = f(t_n + \tfrac{h}{2}, y_n + \tfrac{h}{2}k_2)$
    - $k_4 = f(t_n + h, y_n + hk_3)$
    - $y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)$ (erro local $O(h^5)$, global $O(h^4)$).

## 2. Álgebra Linear Numérica
- **Sistemas Lineares $Ax = b$**:
  - $A \in \mathbb{R}^{n\times n}$ invertível $\iff \det(A)\neq 0 \iff \mathrm{posto}(A)=n$.
  - Fatoração **LU** (geral) ou **Cholesky** ($A = LL^\top$ se simétrica definida positiva).
  - Mínimos quadrados ($m > n$): resolver via QR ou SVD em vez de formar $(A^\top A)$ explicitamente (evita elevar o condicionamento ao quadrado).
- **Autovalores e SVD**:
  - Autovalores: $Av = \lambda v$, raízes de $\det(A - \lambda I) = 0$.
  - **SVD** (existe para qualquer matriz $A \in \mathbb{R}^{m\times n}$): $A = U\Sigma V^\top$, com $U,V$ ortogonais e valores singulares $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.
- **Condicionamento Numérico**:
  - $\kappa_2(A) = \|A\|_2\|A^{-1}\|_2 = \sigma_{\max}/\sigma_{\min}$.
  - Se $\kappa(A) \approx 10^k$, perdem-se aproximadamente $k$ dígitos significativos na solução numérica.

## 3. Série e Transformada de Fourier + FFT
- **Série de Fourier** (período $T$, $\omega_0 = 2\pi/T$):
  $$f(t) = \sum_{n=-\infty}^{\infty} c_n e^{jn\omega_0 t}, \qquad c_n = \frac{1}{T}\int_0^T f(t)e^{-jn\omega_0 t}\,dt$$
- **Transformada de Fourier Contínua (FT)**:
  $$X(\omega) = \int_{-\infty}^{\infty} x(t)e^{-j\omega t}\,dt, \qquad x(t) = \frac{1}{2\pi}\int_{-\infty}^{\infty} X(\omega)e^{j\omega t}\,d\omega$$
  - **Propriedades**: convolução no tempo $\leftrightarrow$ multiplicação na frequência; Parseval: $\int |x(t)|^2 dt = \frac{1}{2\pi}\int |X(\omega)|^2 d\omega$.
- **DFT, FFT, Nyquist e Janelamento**:
  - $X[k] = \sum_{n=0}^{N-1} x[n]e^{-j\frac{2\pi}{N}kn}$; a **FFT** reduz o custo de $O(N^2)$ para $O(N\log N)$.
  - **Critério de Nyquist-Shannon**: para sinal limitado à banda $B$, exige-se amostragem $f_s > 2B$ para evitar *aliasing*; resolução espectral $\Delta f = f_s / N$.
  - **Janelamento**: janelas Hann, Hamming ou Blackman reduzem vazamento espectral (*spectral leakage*) em sinais não periódicos na janela $N$, trocando resolução de lóbulo principal por menor lóbulo lateral.

## 4. Transformada de Laplace e Sistemas Contínuos
Definição unilateral: $F(s) = \mathcal{L}\{f(t)\} = \int_{0^-}^{\infty} f(t)e^{-st}\,dt$, com $s = \sigma + j\omega$.

| Sinal no Tempo $f(t)$ ($t \ge 0$) | Transformada $F(s)$ | Região / Polos |
| :--- | :--- | :--- |
| $\delta(t)$ (impulso) | $1$ | $\forall s$ |
| $u(t)$ (degrau unitário) | $\frac{1}{s}$ | $\mathrm{Re}(s) > 0$ |
| $t^n u(t)$ | $\frac{n!}{s^{n+1}}$ | $\mathrm{Re}(s) > 0$ |
| $e^{-at} u(t)$ | $\frac{1}{s+a}$ | $\mathrm{Re}(s) > -\mathrm{Re}(a)$ |
| $t e^{-at} u(t)$ | $\frac{1}{(s+a)^2}$ | Polo duplo em $-a$ |
| $\sin(\omega t) u(t)$ | $\frac{\omega}{s^2 + \omega^2}$ | Polos $\pm j\omega$ |
| $\cos(\omega t) u(t)$ | $\frac{s}{s^2 + \omega^2}$ | Polos $\pm j\omega$ |
| $e^{-at}\sin(\omega t) u(t)$ | $\frac{\omega}{(s+a)^2 + \omega^2}$ | Polos $-a \pm j\omega$ |
| $e^{-at}\cos(\omega t) u(t)$ | $\frac{s+a}{(s+a)^2 + \omega^2}$ | Polos $-a \pm j\omega$ |

- **Propriedades Operacionais**:
  - Derivada: $\mathcal{L}\{f'(t)\} = sF(s) - f(0^-)$
  - Integral: $\mathcal{L}\{\int_0^t f(\tau)d\tau\} = \frac{F(s)}{s}$
  - Atraso no tempo: $\mathcal{L}\{f(t-\tau)u(t-\tau)\} = e^{-\tau s}F(s)$
  - **Valor Inicial / Final**: $f(0^+) = \lim_{s\to\infty} sF(s)$; $f(\infty) = \lim_{s\to 0} sF(s)$ (válido se todos os polos de $sF(s)$ têm $\mathrm{Re}(p) < 0$).
- **Função de Transferência, Polos/Zeros e Estabilidade**:
  - $H(s) = \frac{Y(s)}{U(s)} = K\frac{\prod (s - z_i)}{\prod (s - p_k)}$ (zeros $z_i$ anulam ganho; polos $p_k$ definem modos naturais).
  - **Critério de Estabilidade**: sistema LTI causal é **BIBO estável** $\iff$ todos os polos satisfazem $\mathrm{Re}(p_k) < 0$ (semi-plano esquerdo aberto; verificável algebricamente via Routh-Hurwitz).
- **Sistemas Canônicos de 1ª e 2ª Ordem**:
  - **1ª Ordem**: $H(s) = \frac{K}{\tau s + 1}$ (polo em $-1/\tau$; resposta ao degrau atinge $63.2\%$ em $t=\tau$ e $\approx 98\%$ em $4\tau$).
  - **2ª Ordem**: $H(s) = \frac{K\omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2}$, polos $s = -\zeta\omega_n \pm \omega_n\sqrt{\zeta^2 - 1}$.
  - Regimes: subamortecido ($0 < \zeta < 1$), crítico ($\zeta = 1$), sobreamortecido ($\zeta > 1$).
  - Sobressinal: $M_p = \exp\!\left(\frac{-\pi\zeta}{\sqrt{1-\zeta^2}}\right)$; tempo de acomodação (faixa 2%): $t_s \approx \frac{4}{\zeta\omega_n}$.

## 5. Transformada Z e Sistemas Discretos
Definição unilateral: $X(z) = \mathcal{Z}\{x[n]\} = \sum_{n=0}^{\infty} x[n]z^{-n}$, com propriedade de atraso $\mathcal{Z}\{x[n-k]\} = z^{-k}X(z)$ (condições nulas).
- **Pares Essenciais**:
  - $\delta[n] \leftrightarrow 1$ | $u[n] \leftrightarrow \frac{1}{1-z^{-1}}$ ($|z|>1$) | $a^n u[n] \leftrightarrow \frac{1}{1-az^{-1}}$ ($|z|>|a|$).
  - $n a^n u[n] \leftrightarrow \frac{az^{-1}}{(1-az^{-1})^2}$ ($|z|>|a|$).
- **Estabilidade no Plano $z$**:
  - Sistema LTI causal $H(z) = \frac{B(z)}{A(z)}$ é **BIBO estável** $\iff$ todos os polos $p_k$ (raízes de $A(z)=0$) estão estritamente dentro do círculo unitário: $|p_k| < 1$.
- **Discretização ($s \to z$) via Tustin / Bilinear**:
  - Mapeamento exato de polos: $z = e^{sT_s}$.
  - **Transformação Bilinear (Tustin)** mapeia $\mathrm{Re}(s)<0 \leftrightarrow |z|<1$ preservando estabilidade:
  $$s \leftarrow \frac{2}{T_s}\frac{1 - z^{-1}}{1 + z^{-1}}$$
  - Para compensar compressão de frequência (*frequency warping*), aplicar *pre-warping*: $\omega_c' = \frac{2}{T_s}\tan\!\left(\frac{\omega_c T_s}{2}\right)$.

## 6. Otimização e Probabilidade Aplicada
- **Condições KKT**:
  - Para $\min f(x)$ s.a. $g_i(x) \le 0$ e $h_j(x) = 0$:
  - Estacionariedade: $\nabla f(x^*) + \sum_i \lambda_i\nabla g_i(x^*) + \sum_j \nu_j\nabla h_j(x^*) = 0$.
  - Viabilidade primal ($g_i \le 0, h_j = 0$), dual ($\lambda_i \ge 0$) e folga complementar ($\lambda_i g_i(x^*) = 0$).
- **Gradiente e Newton**:
  - Gradiente descendente: $x_{k+1} = x_k - \eta\nabla f(x_k)$, converge se $0 < \eta < 2/L$ para $f$ $L$-suave.
  - Método de Newton: $x_{k+1} = x_k - [\nabla^2 f(x_k)]^{-1}\nabla f(x_k)$ (convergência quadrática local; exige Hessiana definida positiva).
- **Probabilidade e Estatística**:
  - Variância: $\mathrm{Var}(X) = \mathbb{E}[X^2]-\mathbb{E}[X]^2$; covariância: $\Sigma = \mathbb{E}[(X-\mu)(X-\mu)^\top]$.
  - Teorema Central do Limite: $\bar{X}_n \xrightarrow{d} \mathcal{N}(\mu, \sigma^2/n)$ para $n$ grande.
  - Desigualdade de Hoeffding ($X_i \in [0,1]$ independentes): $P(|\bar{X}_n - \mu| \ge \epsilon) \le 2e^{-2n\epsilon^2}$.

## 7. Verificação Numérica e Boas Práticas em Python
- **Estabilidade**: evitar cancelamento catastrófico ($a - b$ com $a \approx b$), usar `math.log1p` / `math.expm1` e `softmax` deslocado por $\max(x)$.
- **Tolerâncias**: comparar ponto flutuante com `math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)`, nunca `==`.
- **Conferência Analítica**: testar transformadas e EDOs contra casos fechados conhecidos (degrau, senoide, polo real) e verificar conservação de energia (Parseval).
