# Engenharia Elétrica: Circuitos, Trifásico e Sistemas de Potência (GTD)

Referência técnica de circuitos CC/CA, análise fasorial, sistemas trifásicos equilibrados, GTD e fatores de potência de referência (**ANEEL PRODIST**).

## 1. Circuitos CC/CA, Leis de Kirchhoff e Equivalentes
- **Lei de Ohm e Potência CC**:
  - $V = R \cdot I$, $P = V \cdot I = I^2 R = \frac{V^2}{R}$.
  - Associação série: $R_{\text{eq}} = \sum R_i$; associação paralela: $\frac{1}{R_{\text{eq}}} = \sum \frac{1}{R_i}$.
- **Leis de Kirchhoff**:
  - **LKC (Nós)**: $\sum I_{\text{entrada}} = \sum I_{\text{saída}}$ (conservação de carga elétrica em qualquer nó).
  - **LKT (Malhas)**: $\sum V_k = 0$ ao longo de qualquer caminho fechado (conservação de energia).
- **Equivalentes de Thévenin e Norton**:
  - Qualquer rede linear bilateral de dois terminais reduz-se a uma fonte $V_{\text{th}}$ em série com $Z_{\text{th}}$ (Thévenin) ou uma fonte $I_N = V_{\text{th}}/Z_{\text{th}}$ em paralelo com $Z_N = Z_{\text{th}}$ (Norton).
  - Para obter $Z_{\text{th}}$ sem fontes dependentes: anular fontes independentes (fonte de tensão $\to$ curto-circuito; fonte de corrente $\to$ circuito aberto).
  - Com fontes dependentes: aplicar fonte de teste $V_{\text{teste}}$ e calcular $Z_{\text{th}} = V_{\text{teste}} / I_{\text{teste}}$.
- **Máxima Transferência de Potência**:
  - Em CC: $R_L = R_{\text{th}}$ ($\eta = 50\%$).
  - Em CA: $Z_L = Z_{\text{th}}^*$ (conjugado complexo, cancelando a reatância equivalente).

## 2. Fasores, Impedância Complexa e Ressonância RLC
- **Transformada Fasorial** (regime senoidal permanente em $\omega = 2\pi f$):
  - $v(t) = V_m \cos(\omega t + \theta) \leftrightarrow \mathbf{V} = V_{\text{rms}}\angle\theta$, onde $V_{\text{rms}} = \frac{V_m}{\sqrt{2}}$.
  - No domínio fasorial: $\frac{d}{dt} \leftrightarrow j\omega$ e $\int dt \leftrightarrow \frac{1}{j\omega}$.
- **Impedância e Reatâncias**:
  - Reatância indutiva: $X_L = \omega L = 2\pi f L$ (tensão adianta $90^\circ$ da corrente).
  - Reatância capacitiva: $X_C = \frac{1}{\omega C} = \frac{1}{2\pi f C}$ (corrente adianta $90^\circ$ da tensão).
  - Impedância complexa RLC série:
    $$Z = R + j\left(\omega L - \frac{1}{\omega C}\right), \qquad |Z| = \sqrt{R^2 + (X_L - X_C)^2}, \qquad \varphi = \arctan\!\left(\frac{X_L - X_C}{R}\right)$$
  - Carga indutiva ($X_L > X_C \implies \varphi > 0$); carga capacitiva ($X_C > X_L \implies \varphi < 0$).
- **Ressonância RLC**:
  - Condição $X_L = X_C \implies \varphi = 0$ (impedância mínima $Z = R$ em série; máxima em paralelo ideal):
    $$f_0 = \frac{1}{2\pi\sqrt{LC}}, \qquad \omega_0 = \frac{1}{\sqrt{LC}}$$
  - Fator de qualidade série: $Q_{\text{res}} = \frac{\omega_0 L}{R} = \frac{1}{\omega_0 R C}$; largura de banda de meia potência: $\Delta f = \frac{f_0}{Q_{\text{res}}}$.

## 3. Sistemas Trifásicos Equilibrados e Triângulo de Potências
- **Relações Tensão/Corrente de Linha ($V_L, I_L$) e de Fase ($V_f, I_f$)**:
  - **Ligação Estrela (Y)**: $V_L = \sqrt{3}\,V_f$ (em sequência positiva ABC, $V_{AB}$ adianta $V_{AN}$ em $30^\circ$) e $I_L = I_f$.
  - **Ligação Triângulo ($\Delta$)**: $V_L = V_f$ e $I_L = \sqrt{3}\,I_f$ ($I_A$ atrasa $I_{AB}$ em $30^\circ$).
- **Potência em Sistemas Equilibrados** (válido tanto em Y quanto em $\Delta$):
  - **Potência Aparente**: $S = \sqrt{3}\,V_L\,I_L = 3\,V_f\,I_f$ ($\text{VA}$ ou $\text{kVA}$).
  - **Potência Ativa**: $P = S\cos\varphi = \sqrt{3}\,V_L\,I_L\cos\varphi$ ($\text{W}$ ou $\text{kW}$).
  - **Potência Reativa**: $Q = S\sin\varphi = \sqrt{3}\,V_L\,I_L\sin\varphi$ ($\text{var}$ ou $\text{kvar}$).
- **Triângulo de Potências e Verificação Cruzada**:
  - Fator de potência: $\text{FP} = \cos\varphi = \frac{P}{S}$.
  - Identidades independentes de consistência: $S = \sqrt{P^2 + Q^2}$ e $P = n_{\text{fases}} \cdot I_f^2 \cdot R$.

## 4. Geração, Transmissão, Distribuição (GTD) e Transformadores
- **Transformador Ideal**:
  - Relação de espiras $a = \frac{N_1}{N_2} = \frac{V_1}{V_2} = \frac{I_2}{I_1}$, conservando potência aparente $S_1 = S_2$.
  - Impedância do secundário referida ao primário: $Z'_2 = a^2 Z_2$.
- **Transformador Real (Circuito Equivalente)**:
  - Série: resistência dos enrolamentos ($R_{\text{eq}}$) e reatância de dispersão ($X_{\text{eq}}$), medidas via **ensaio de curto-circuito**.
  - Paralelo (magnetização): perdas no núcleo por histerese e Foucault ($R_c$) e reatância de magnetização ($X_m$), medidas via **ensaio a vazio**.
  - **Regulação de Tensão**: $RV(\%) = \frac{V_{2,\text{vazio}} - V_{2,\text{plena carga}}}{V_{2,\text{plena carga}}} \times 100$.
  - **Rendimento**: $\eta = \frac{P_{\text{saída}}}{P_{\text{saída}} + P_{\text{núcleo}} + P_{\text{cobre}}(I^2 R_{\text{eq}})}$, máximo quando perdas no ferro igualam perdas no cobre.
- **Perdas $I^2R$ na Transmissão**:
  - Para transmitir potência ativa fixa $P$ em tensão de linha $V_L$: $I_L = \frac{P}{\sqrt{3}\,V_L\cos\varphi}$.
  - Perda Joule nos três condutores: $P_{\text{perda}} = 3\,I_L^2\,R_{\text{linha}} = \frac{P^2 R_{\text{linha}}}{V_L^2 \cos^2\varphi}$, justificando transmissão em extra-alta tensão ($138\text{–}765\text{ kV}$).

## 5. Correção de Fator de Potência (ANEEL PRODIST)
- **Exigência Regulatória (PRODIST Módulo 8)**:
  - Unidades consumidoras no Brasil devem manter **$\cos\varphi \ge 0{,}92$** (fator de potência de referência).
  - Janela horária típica: FP indutivo abaixo de $0{,}92$ penalizado durante o dia (06h–00h) e FP capacitivo abaixo de $0{,}92$ penalizado na madrugada (00h–06h), gerando cobrança de $E_{\text{RE}}$ e $D_{\text{RE}}$.
- **Dimensionamento do Banco de Capacitores**:
  - Para elevar o FP de $\cos\varphi_1$ até $\cos\varphi_2 \ge 0{,}92$ mantendo $P$ constante:
    $$Q_c = P\left(\tan\varphi_1 - \tan\varphi_2\right), \qquad C_{\text{fase}} = \frac{Q_c}{n_{\text{fases}} \cdot 2\pi f \cdot V_f^2}$$
  - Em redes com elevada distorção harmônica (inversores de frequência, retificadores), avaliar indutor de dessintonia ($p = 7\%$ ou $14\%$) para evitar amplificação por ressonância com a impedância do transformador.

## 6. Validação Obrigatória via `math_sandbox.py`
Nunca confie em contas manuais de impedância, potência ou estabilidade: valide via `dispatch_math_operation` em `nova_forge/math_sandbox.py`:
- **`op="electrical_circuit"`**: calcula $X_L, X_C, |Z|, \varphi, I_f, P, Q, S, f_0, Q_c$ e $C_{\text{fase}}$ para `target_pf` quando fornecido, executando a verificação cruzada `power_triangle_and_i2r_crosscheck`. **NUNCA invente tensão, resistência, frequência ou número de fases:**
  ```json
  {
    "op": "electrical_circuit",
    "voltage_v": "<TENSAO_EFICAZ_V>",
    "r_ohm": "<RESISTENCIA_OHM>",
    "l_henry": "<INDUTANCIA_H_OPCIONAL>",
    "c_farad": "<CAPACITANCIA_F_OPCIONAL>",
    "freq_hz": "<FREQUENCIA_HZ>",
    "phases": "<1_OU_3>",
    "target_pf": "<OPCIONAL_EX_0.92>"
  }
  ```
- **`op="bode_response"`**: avalia magnitude (dB) e fase (graus) entre `w_min` e `w_max` para filtros RLC, compensadores e malhas de controle.
- **`op="transfer_laplace"`**: extrai polos, zeros e estabilidade BIBO ($\mathrm{Re}(p_k) < 0$) de funções de transferência $H(s) = \text{num}(s)/\text{den}(s)$.
  ```json
  {"op": "transfer_laplace", "num": ["<COEF_NUM>"], "den": ["<COEF_DEN>"]}
  ```
