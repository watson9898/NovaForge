# Manutenção Preditiva de Motores Elétricos (ISO 20816-3 & FFT)

Guia técnico de referência para diagnóstico vibratório e térmico de motores elétricos industriais.

## 1. Norma ISO 20816-3: Limites de Severidade Vibratória
A **ISO 20816-3** (substituta oficial da **ISO 10816-3**) avalia a velocidade global de vibração em **mm/s RMS** na faixa de frequência de **10 Hz a 1000 Hz**, medida nos mancais nas direções horizontal, vertical e axial:

| Grupo de Máquina | Potência Nominal | Base / Suporte | Zona A (Nova) | Zona B (Aceitável) | Zona C (Alerta) | Zona D (Crítico) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Grupo 1** | $> 300\text{ kW}$ | Rígida | $\le 2{,}3$ | $\le 4{,}5$ | $\le 7{,}1$ | $> 7{,}1$ |
| **Grupo 1** | $> 300\text{ kW}$ | Flexível | $\le 3{,}5$ | $\le 7{,}1$ | $\le 11{,}0$ | $> 11{,}0$ |
| **Grupo 2** | $15\text{–}300\text{ kW}$ | Rígida | $\le 1{,}4$ | $\le 2{,}8$ | $\le 4{,}5$ | $> 4{,}5$ |
| **Grupo 2** | $15\text{–}300\text{ kW}$ | Flexível | $\le 2{,}3$ | $\le 4{,}5$ | $\le 7{,}1$ | $> 7{,}1$ |

- **Classificação da Base**: considera-se suporte **rígido** quando a primeira frequência natural do conjunto máquina-fundação é superior à frequência de excitação principal (eixo); caso contrário, classifica-se como **flexível**.
- **Interpretação Operacional das Zonas**:
  - **Zona A**: máquinas recém-comissionadas ou revisadas (operação irrestrita).
  - **Zona B**: aceitável para operação contínua irrestrita a longo prazo.
  - **Zona C**: insatisfatória para operação contínua — agendar manutenção corretiva e investigar espectro **FFT**.
  - **Zona D**: severidade capaz de causar dano físico imediato — planejar parada / *trip*.

## 2. Assinaturas Espectrais FFT de Falhas em Motores
Conversão fundamental de rotação para frequência síncrona de eixo: $f_r = \frac{\text{RPM}}{60}\text{ (Hz)}$. No Brasil, a frequência nominal da rede é $f_{\text{linha}} = 60\text{ Hz}$ (velocidade síncrona $n_s = \frac{120 f_{\text{linha}}}{p}$ para $p$ polos):

| Modo de Falha | Assinatura Dominante no Espectro FFT | Direção / Características |
| :--- | :--- | :--- |
| **Desbalanceamento** | Pico dominante em **$1\times\text{RPM}$ ($1f_r$)** | Predominantemente **radial**; amplitude escala com $\omega^2$ |
| **Desalinhamento** | Pico elevado em **$2\times\text{RPM}$ ($2f_r$)** (e $1f_r$) | Forte componente **axial** (angular) ou radial com $180^\circ$ de fase (paralelo) |
| **Folga mecânica** | Série harmônica **$1\times, 2\times, 3\times, 4\times\dots$** | Em folgas severas (mancal/base), surgem sub-harmônicos ($0{,}5\times, 1{,}5\times$) |
| **Defeito elétrico / entreferro** | **$2\times f_{\text{linha}} = 120\text{ Hz}$** (rede 60 Hz) | Bandas laterais de passagem de polos $\pm f_p = \pm 2 s f_{\text{linha}}$ |
| **Barra rotórica trincada** | Bandas laterais $f_r \pm 2 s f_{\text{linha}}$ | Modulação visível também no espectro de corrente do estator (MCSA) |

- **Escorregamento ($s$)**: $s = \frac{n_s - \text{RPM}}{n_s}$ (ex.: motor de 4 polos em 60 Hz tem $n_s = 1800\text{ RPM}$; operando a $1770\text{ RPM}$, $s = 0{,}0167$ e $f_p = 2 \cdot 0{,}0167 \cdot 60 = 2{,}0\text{ Hz}$).

## 3. Cinemática de Rolamentos (FTF, BPFO, BPFI, BSF)
Para rolamento com **anel interno girante** à frequência $f_r$, contendo $n$ elementos rolantes (`n_balls`), diâmetro da esfera/rolo $d$ (`ball_dia_mm`), diâmetro primitivo $D$ (`pitch_dia_mm`) e ângulo de contato $\beta$ (`contact_angle_deg`), define-se $\gamma = \frac{d}{D}\cos\beta$:
- **FTF** (*Fundamental Train Frequency* — gaiola):
  $$\text{FTF} = \frac{f_r}{2}(1 - \gamma)$$
- **BPFO** (*Ball Pass Frequency Outer* — defeito na pista externa):
  $$\text{BPFO} = \frac{n\,f_r}{2}(1 - \gamma) = n \cdot \text{FTF}$$
- **BPFI** (*Ball Pass Frequency Inner* — defeito na pista interna):
  $$\text{BPFI} = \frac{n\,f_r}{2}(1 + \gamma)$$
  *(Costuma apresentar bandas laterais em $\text{BPFI} \pm f_r$ pela modulação ao cruzar a zona de carga.)*
- **BSF** (*Ball Spin Frequency* — defeito no elemento rolante):
  $$\text{BSF} = \frac{D}{2d}\,f_r\,(1 - \gamma^2)$$
  *(Gera impactos visíveis principalmente em **$2\times\text{BSF}$**, pois o defeito toca alternadamente a pista interna e a externa a cada volta da esfera.)*
- **Identidade Exata de Checagem Cinemática**: independente do ângulo $\beta$ e da razão $d/D$, deve valer exatamente:
  $$\text{BPFO} + \text{BPFI} = n \cdot f_r$$
- **Estágios de Degradação do Rolamento**:
  1. **Estágio 1** ($> 20\text{ kHz}$, ultrassom/envelope): microfissuras iniciais sem aumento no RMS 10–1000 Hz.
  2. **Estágio 2** ($500\text{–}2000\text{ Hz}$): ressonância natural do mancal excitada por impactos.
  3. **Estágio 3**: picos discretos nítidos de **BPFO/BPFI/BSF** com harmônicos e bandas laterais no espectro FFT.
  4. **Estágio 4**: elevação do piso de ruído banda larga (*noise floor*), aumento brusco de RMS e temperatura — falha iminente.

## 4. Monitoramento Térmico e Classes de Isolamento
- **Classes de Isolamento Térmico (IEC 60085 / NEMA MG 1)** (base ambiente de $40\,^\circ\text{C}$):
  - **Classe B**: temperatura máxima total **$130\,^\circ\text{C}$** (elevação $\Delta T = 80\text{ K}$ + $10\text{ K}$ ponto quente).
  - **Classe F**: temperatura máxima total **$155\,^\circ\text{C}$** (elevação $\Delta T = 105\text{ K}$ + $10\text{ K}$ ponto quente).
  - **Classe H**: temperatura máxima total **$180\,^\circ\text{C}$** (elevação $\Delta T = 125\text{ K}$ + $15\text{ K}$ ponto quente).
- **Lei de Arrhenius (Degradação Térmica)**: cada aumento sustentado de **$+10\,^\circ\text{C}$** acima do limite nominal da classe reduz aproximadamente pela **metade** a vida útil remanescente do isolamento do estator.
- **Pontos de Monitoramento**: cabeças de bobina do estator (RTD PT100/termistor PTC), mancais DE/NDE (degradação acelerada da graxa acima de $85\text{–}95\,^\circ\text{C}$) e termografia da caixa de ligação para detectar desequilíbrio de contato.

## 5. Validação Obrigatória via `math_sandbox.py`
Utilize sempre `dispatch_math_operation` em `nova_forge/math_sandbox.py` para evitar erros de tabela ou cinemática:
- **`op="motor_vibration"`**: classifica a zona ISO 20816-3 somente quando `rpm`, `rms_mm_s`, `motor_power_kw` e `support` forem **explicitamente informados pelo usuário**. **NUNCA invente medições ausentes nem copie valores de exemplos.** Esquema de entrada (substitua pelos valores medidos reais):
  ```json
  {
    "op": "motor_vibration",
    "rpm": "<RPM_MEDIDO>",
    "rms_mm_s": "<VELOCIDADE_RMS_MM_S_MEDIDA>",
    "motor_power_kw": "<POTENCIA_NOMINAL_KW>",
    "support": "<rigid | flexible>",
    "line_freq_hz": "<OPCIONAL_50_OU_60>"
  }
  ```
- **`op="fft"`**: processa um vetor de amostras temporais (`samples`, `sample_rate_hz`, `top_k`) respeitando Nyquist ($f_s > 2 f_{\max}$). Envie apenas amostras reais fornecidas pelo usuário:
  ```json
  {
    "op": "fft",
    "samples": ["<AMOSTRA_1>", "<AMOSTRA_2>", "..."],
    "sample_rate_hz": "<FS_HZ>",
    "top_k": 5
  }
  ```
