<p align="center"><img src="assets/novaforge_icon.svg" width="96" alt="NovaForge"></p>
<h1 align="center">NovaForge 5.3.0</h1>
<p align="center"><strong>Engenharia, cálculos verificáveis, verificação formal Lean 4, projetos certificados e modelagem 3D no seu computador</strong></p>
<p align="center">
  <a href="https://github.com/watson9898/NovaForge/releases/latest"><img alt="Versão estável" src="https://img.shields.io/github/v/release/watson9898/NovaForge?color=16836d"></a>
  <img alt="Verificação formal Lean 4 integrada" src="https://img.shields.io/badge/verificação_formal-Lean_4-16836d">
  <img alt="OOD cego 83,8% acerto numérico" src="https://img.shields.io/badge/OOD_cego-83.8%25_numérico-16836d">
  <a href="LICENSE"><img alt="Licença MIT" src="https://img.shields.io/badge/licença-MIT-16836d"></a>
</p>
<p align="center"><a href="https://github.com/watson9898/NovaForge/releases/download/v5.3.0/NovaForge-5.3.0.zip"><strong>Baixar para Windows</strong></a> · <a href="#instalação">Instalação</a> · <a href="#verificação-formal-com-lean-4">Lean 4</a> · <a href="#novaforge-e-ollama">Comparação com Ollama</a> · <a href="#criador">Criador</a></p>

Um motor gira a **1.770 rpm**. Qual é a frequência de rotação? O NovaForge converte a medida para **29,5 Hz**, mostra a unidade e registra a operação. Se a próxima tarefa for desenhar um flange, você pode definir as medidas em JSON, gerar o STL e conferir a malha no mesmo terminal.

![Terminal do NovaForge em execução no Windows](assets/terminal.png)

## Por que o NovaForge foi criado

O NovaForge permite realizar tarefas de engenharia com instruções em português. O projeto segue quatro princípios.

- **Cálculos reproduzíveis.** Quando há uma operação conhecida, o programa pode usar uma fórmula ou um conversor de unidades. O resultado fica disponível para conferência.
- **Limites explícitos.** O verificador procura números incompatíveis com os resultados das ferramentas. Se faltar uma medida, o sistema pode pedir o dado ou sinalizar revisão.
- **Processamento local.** O cálculo e a geração de STL funcionam sem pesos de IA. O chat usa modelos locais e há uma consulta opcional à nuvem com `/nuvem`. Esse comando envia a pergunta ao OpenRouter e requer uma chave própria.
- **Acesso e controle.** Código aberto sob licença MIT, sem anúncios. Os dados do usuário ficam separados da instalação. Cada modelo e serviço externo tem termos próprios.

## Da especificação ao STL

![Flange com furo central, rasgo de chaveta e oito furos rebaixados](examples/flange.png)

O NovaForge combinou três cilindros e subtraiu os furos e o rasgo. O arquivo mede **96 × 96 × 23 mm**, com 10.346 triângulos, um componente, malha fechada e nenhum triângulo degenerado detectado. O Blender renderizou o STL para esta página. A cor é ilustrativa. O exemplo não foi ensaiado sob carga.

[Abrir o STL no GitHub](examples/flange.stl) · [Ver as medidas em JSON](examples/flange.json)

Na raiz do projeto, reproduza a peça com um nome novo e inspecione o arquivo gravado.

```powershell
python -m nova_forge stl meu-flange.stl --spec examples/flange.json
python -m nova_forge stl meu-flange.stl
```

| Conversão de unidades | Inspeção do STL |
|---|---|
| ![Conversão de 1770 rpm para 29,5 Hz](assets/unidades.png) | ![Relatório do flange gerado](assets/malha.png) |

Capturas de uma sessão real do terminal com o nome do computador e o caminho pessoal ocultos.

## O que você pode fazer

| Tarefa | Como começar | Resultado |
|---|---|---|
| Engenharia e matemática | `/calcular 17*3`, `/unidades`, `/analisar` | Expressões, cálculo simbólico, conversões SI, análise dimensional, vigas, vibração, controle e incerteza conforme a operação e os dados fornecidos |
| Verificação formal (Lean 4) | `/provar`, `/perfil formal`, `nova-forge lean` | Verificação de teoremas e invariantes de engenharia no kernel Lean 4 (sem `sorry`/`axiom`), ciclo automático de correção IA ↔ Lean e biblioteca `lean/NovaForge` |
| Modelagem paramétrica | `/perfil cad` e `/stl` | Combinar sólidos, abrir furos, gerar STL binário ou avaliar uma malha existente |
| Documentação | `/laudo` e `/exportar` | Relatório Markdown de cálculo com hash ou exportação da resposta |
| Biblioteca local | `/indexar`, `/buscar`, `/vetores` | Busca textual em guias e documentos, com busca vetorial opcional |
| Código | `/arquivos`, `/simbolos`, `/testar` | Inspeção do projeto, análise sintática e execução de trechos Python confiáveis |
| Assistentes locais | `/modelos`, `/usar`, `/modo`, `/perfil` | Seleção de modelo e modos rápido, código, agente, automático e conselho |
| Memória e avaliação | `/memoria`, `/aprender`, `/avaliar` | Registrar fatos e regras, recuperar contexto e avaliar respostas |
| Integrações | `python -m nova_forge mcp` ou `python -m nova_forge serve` | Servidor MCP por entrada e saída padrão ou API HTTP opcional |

No terminal, use `/ajuda` para consultar os comandos. O perfil CAD orienta a elaboração da especificação. A geração direta abrange as primitivas e operações descritas abaixo. Escultura orgânica e reconstrução a partir de fotografias ficam fora desse gerador.

## NovaForge e Ollama

O [Ollama](https://docs.ollama.com/api/generate) permite executar modelos e também oferece [chamadas de ferramentas](https://docs.ollama.com/capabilities/tool-calling). O NovaForge inclui ferramentas de engenharia, verificação numérica e CAD. Pode reaproveitar modelos compatíveis do acervo local do Ollama. Para o chat local, usa o executável `llama-server`.

| Uso | NovaForge 5.0 | Modelo via Ollama |
|---|---|---|
| Conversão de unidades | Rota direta com fórmula e unidade de saída | Pode gerar a resposta em texto ou chamar um conversor integrado pelo aplicativo |
| Conferência de números | Compara afirmações com resultados registrados | A aplicação cliente pode implementar a conferência |
| STL | Gera e reabre o arquivo pelo comando `stl` | A geração do arquivo exige uma ferramenta CAD conectada ou execução de código |
| Conversa e gestão de modelos | Perfis de engenharia e seleção entre modelos locais disponíveis | Interface geral para obter e executar modelos |

### Experimento de conversão de rpm para Hz

| Caminho testado | Acertos em 10 perguntas | Tempo mediano |
|---|---:|---:|
| NovaForge, normalização e cálculo local em Python | 10/10 | 0,406 ms |
| Qwen 2.5 3B pelo Ollama, geração de texto sem ferramentas | 2/10 | 191,053 ms |

No caso de 1.770 rpm, a referência é 1.770 ÷ 60 = 29,5 Hz. O NovaForge retornou 29,5 e o modelo retornou 55,5. Em 1.230 rpm, ambos retornaram 20,5.

**Como interpretar.** Este teste mede o benefício de usar uma fórmula conhecida em dez perguntas da mesma família. O primeiro tempo cobre uma função Python no processo. O segundo inclui HTTP local e geração de texto. Não mede o tempo do chat completo, a velocidade relativa dos motores de inferência ou a qualidade geral do Ollama. Um aplicativo que conecte o mesmo conversor ao Ollama também pode obter o resultado exato.

Windows 11, GTX 1650 de 4 GB, 16 GB de RAM, Python 3.13.17 e Ollama 0.40.26 com `qwen2.5:3b`. Uma entrada de aquecimento foi descartada. Temperatura zero, limite de 32 tokens e uma execução por entrada. A resposta deve ser um número equivalente a rpm ÷ 60. Com o modelo disponível e o Ollama ativo, execute `python -m evals.compare_rpm`.

[Consultar todas as respostas e tempos](evals/rpm.json) · [Examinar o código do teste](evals/compare_rpm.py)

---

## Instalação

### Windows com o ZIP da release

Extraia o ZIP completo. Com Python 3.11 a 3.13 no PATH e internet para as dependências, execute `Instalar.cmd`. O instalador verifica os arquivos, cria um ambiente Python isolado em `%LOCALAPPDATA%\Programs\NovaForge` e adiciona atalhos ao menu Iniciar e à Área de Trabalho. Se a instalação for interrompida, execute o mesmo comando na pasta instalada.

O ZIP não inclui pesos de IA nem o motor de inferência. Para conversar, configure o llama-server e um modelo GGUF compatível ou use uma instalação compatível do Ollama. A geração paramétrica via comando `stl` funciona sem modelo de linguagem.

Para remover, feche o aplicativo e use **Configurações → Aplicativos → Aplicativos instalados → NovaForge**. O desinstalador preserva uma cópia em `%LOCALAPPDATA%\NovaForge\Backup-...` e mantém os dados locais.

### Instalação pelo código-fonte

```bash
# Instalação com CAD e cálculos (sem dependência web/starlette)
pip install -e ".[full]"

# Opcional: servidor HTTP compatível com Ollama/OpenAI
pip install -e ".[web]"
```

Requisitos: Python 3.11+ e `llama-server` local com modelo GGUF (padrão v5.0: **Qwen2.5-3B-Instruct Q4_K_M**, ~1,8 GB, cabe inteiro em 4 GB VRAM).

---

Para o chat, indique o executável em `NOVA_LLAMA_SERVER` se ele não estiver no PATH. Coloque um GGUF compatível em `models/` ou use modelos locais detectados no Ollama. No Windows instalado pelo ZIP, abra o PowerShell na pasta do aplicativo e use `.\.venv\Scripts\python.exe` no lugar de `python` nos exemplos.

## Uso rápido

```bash
# Diagnóstico local (GPU, VRAM, modelos, banco FTS5)
python -m nova_forge doctor

# Consulta direta no terminal
python -m nova_forge ask "meu motor gira a 1.770 rotações por minuto, quantos hertz dá isso?"

# Subir servidor local residente (opcional, requer [web])
python -m nova_forge serve

# Rodar suíte de testes e benchmarks
python -m unittest discover -s tests
python evals/run_eval.py
python evals/run_ood.py --set dev
```

---

## Modelagem 3D e STL

Instale o extra com `python -m pip install -e ".[cad]"`. O perfil geral identifica pedidos de STL e modelagem 3D. Para manter o especialista nas perguntas seguintes, use `/perfil cad`. No chat, gere uma placa de 20 × 15 × 4 mm com furo de 5 mm assim

```text
/stl placa.stl | {"op":"difference","parts":[{"op":"box","size":[20,15,4]},{"op":"cylinder","diameter":5,"height":6}]}
/stl placa.stl
```

No PowerShell, use uma pasta de destino existente. A geração funciona offline sem carregar o modelo de linguagem.

```powershell
'{"op":"box","size":[20,15,4]}' | python -X utf8 -m nova_forge stl placa.stl --spec -
python -X utf8 -m nova_forge stl placa.stl
```

Também é possível usar `--spec projeto.json`. As primitivas são centradas na origem. Use `box` com `size`, `sphere` com `diameter` ou `cylinder` em Z com `diameter` e `height`. Combine sólidos em `parts` usando `union`, `intersection` ou `difference` (primeiro menos os demais). Cada objeto aceita `rotate` em graus XYZ seguido de `at` em mm XYZ.

O gerador reabre os bytes STL antes de gravar e recusa sobrescrita. O relatório assume mm e informa dimensões, volume em mm³, componentes conectados da superfície, fechamento, orientação e triângulos degenerados. Confira folgas, espessuras, resistência e suportes no projeto e no fatiador. A verificação geométrica não garante impressão bem-sucedida.

## Verificação formal com Lean 4

O NovaForge integra o assistente de provas **Lean 4** (criado por Leonardo de Moura) como camada opcional de verificação formal *fail-closed* — bloqueando `sorry`, `admit`, `axiom` customizado, `unsafe` e `native_decide`. Quando o compilador `lean` está instalado localmente (via [elan](https://lean-lang.org/lean4/doc/setup.html) ou `NOVA_LEAN_BIN`), blocos ```` ```lean ```` nas respostas da IA são compilados e verificados no kernel do Lean; se houver erro, o diagnóstico exato volta para a IA corrigir automaticamente.

```bash
# Status do compilador Lean 4 local
python -m nova_forge lean --status

# Verificar prova formal inline
python -m nova_forge lean --code "theorem rpm_ok : (17700 : Nat) = 60 * 295 := by omega"

# Verificar invariante de engenharia (fator de segurança exato)
python -m nova_forge lean '{"op":"safety_factor","allowable":250,"actual":100,"min_fs":1.5}'

# Verificar um módulo da biblioteca formal embutida (lean/NovaForge)
python -m nova_forge lean lean/NovaForge/Units.lean
```

No chat interativo, use `/provar` ou `/perfil formal`. Via servidor MCP, a ferramenta `novaforge_lean_verify` expõe o mesmo verificador para agentes externos. A pasta `lean/` contém uma biblioteca inicial 100% offline de invariantes de engenharia (`NovaForge.Units`, `NovaForge.Safety` e `NovaForge.Control`) que compila sem precisar baixar a Mathlib.

## Como conferir os resultados

| Avaliação local | Resultado |
|---|---|
| Testes unitários e de integração | 92 de 92 passaram |
| Casos fixos de regressão | 92 de 92 passaram |
| Física e matemática com três sementes | 126 de 126 passaram |
| Reconciliação e aprendizado | 17 de 17 passaram |
| Isolamento de código nos casos avaliados | 14 de 14 passaram |

Em uma rodada separada com perguntas variadas de desenvolvimento (`python evals/run_ood.py --set dev`), o encaminhamento para a ferramenta correta atingiu **70%** em 90 itens e o acerto numérico ficou em **60,29%** em 68 itens. O sistema se absteve corretamente em 4 de 10 casos com informações insuficientes. Esses resultados ajudam a entender por que ainda é preciso revisar respostas abertas.

Para repetir a avaliação independente, execute `python evals/independent_eval.py --seeds 20261226,99991,314159`. O [histórico de experimentos](evals/RESULTS.md) registra outras configurações de modelo e medições do desenvolvimento.

## Como uma pergunta vira um resultado

1. O normalizador identifica unidades, vírgulas decimais e variações de escrita.
2. O roteador procura operações diretas. Para pedidos mais complexos, o sistema pode consultar um modelo e dividir a tarefa em etapas.
3. As ferramentas calculam valores e registram sua origem. O verificador procura divergências entre os números da resposta e os resultados disponíveis.
4. Para CAD, o usuário revisa os parâmetros e executa `/stl`. A especificação aceita dados JSON e o gerador reabre a malha serializada antes de gravá-la.

## Limitações conhecidas

- **Sandbox de código não é fronteira de segurança para código hostil:** a auditoria AST e os hooks em Python evitam acidentes comuns, mas apenas o isolamento de processo/SO (Job Object) oferece contenção real. Não execute código não confiável sem container/VM dedicada.
- **Não certifica normas técnicas:** cálculos de vibração (ISO 20816-3), estruturas e incerteza (GUM) são ferramentas de apoio à engenharia e não substituem laudo assinado por engenheiro habilitado nem a consulta à norma oficial vigente.
- **Perguntas compostas complexas:** o roteamento exato em `compound` ficou em ~66,7 % no conjunto cego com `qwen2.5:3b` (parcial 80,0 %); consultas muito longas com múltiplas subtarefas podem se beneficiar de dividir a pergunta ou de fine-tuning LoRA futuro (Fase F5).
- **Prosa conceitual sem ferramenta:** respostas puramente textuais sem cálculo ou fonte recuperada são marcadas como `unverified_prose` e não têm garantia determinística.

## Criador

Criado por **[Watson Lopes](https://github.com/watson9898/NovaForge/blob/main/AUTOR.md)**.

## Contribua

Se o NovaForge ajudou no seu projeto, dê uma estrela no GitHub. Para sugerir melhorias, [abra uma issue](https://github.com/watson9898/NovaForge/issues/new) com um exemplo reproduzível, o resultado esperado e o resultado observado. Remova dados pessoais antes de compartilhar arquivos ou capturas.

[Licença MIT](LICENSE) · O instalador e os exemplos são gratuitos.
