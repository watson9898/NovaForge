# Engenharia experimental e reprodutibilidade

## Evidências e fontes
Especifique uma pergunta falsificável. Fixe previamente a unidade de análise, a linha de base, a métrica e o limiar. Registre versão do método, entradas sintéticas, sementes, ambiente e duração. Separe o estudo exploratório do teste final. Trate rótulos do modelo como hipóteses. Localize o trecho primário e sua página física antes de citar.

## Sensores e microcontroladores
Para um sensor de temperatura ligado a um ESP32, confirme modelo, protocolo, resolução, alimentação e ciclo de aquisição. Diferencie valor zero, leitura inválida e dado ausente. Compare com referência em várias condições e registre incerteza. Ensaios de bancada devem isolar falhas de cabo, energia, software e calibração.

## Avaliação de recuperação
Para cada pergunta reserve uma fonte esperada anotada por um revisor. Meça a proporção de consultas em que o primeiro resultado é relevante e a posição recíproca média. Inclua perguntas sem resposta. Compare busca lexical e vetorial nas mesmas perguntas. Resultados do conjunto de desenvolvimento não medem generalização.

## Processamento de sinais
Ao estimar frequências com FFT, declare frequência de amostragem, duração, resolução e janela. Use sinais sintéticos de referência. Verifique vazamento espectral, aliasing e erro de amplitude. No livro Think DSP procure spectral leakage, sampling e aliasing.
