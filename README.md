[![Status](https://img.shields.io/badge/Status-Concluído-brightgreen)]()
[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers%204.36-yellow.svg)](https://huggingface.co/docs/transformers)
[![Modelo](https://img.shields.io/badge/Modelo-T5--small%20(60M)-orange.svg)](https://huggingface.co/t5-small)
[![BLEU](https://img.shields.io/badge/BLEU-75.3-success.svg)]()

# NLP PT-BR → Libras: interpretação simultânea de áudio com Transformers 🤟

**Sistema ponta a ponta de NLP que ouve português falado e devolve a frase na estrutura gramatical da Libras
(glosa). Montei um corpus bilíngue de 91.995 pares do zero, fiz o fine-tuning de um T5 com tokenizador
adaptado e cheguei a BLEU 75,3 em 999 frases, com tradução 6,4× mais rápida que o VLibras.**

Trabalho de Conclusão de Curso em Engenharia de Computação, FURG (2024), com dois artigos publicados na IEEE.

---

## O que este projeto entrega

| | O que eu fiz (X) | Como medi (Y) | Como fiz (Z) |
|---|---|---|---|
| **1** | Construí do zero o **dataset supervisionado** que não existia para a tarefa | 91.995 pares PT-BR → glosa no corpus final; até 120.000 pares nas versões testadas | textos do corpus AC/DC (Linguateca) e da Wikipédia, limpeza e corte em 42 caracteres para evitar truncamento, glosas geradas pelo tradutor por regras `vlibras-translate` e exportadas em JSON no formato do Hugging Face `datasets` |
| **2** | Treinei um **modelo neural de tradução** que reproduz o tradutor por regras com qualidade e muito menos custo | **BLEU 75,3** em 999 frases; as 999 frases traduzidas em **209 s, contra 1.335 s** do VLibras (−84,3%, 6,4× mais rápido) | fine-tuning Seq2Seq do `t5-small` (60 M parâmetros) com o `Seq2SeqTrainer` do Hugging Face, em 7 experimentos que levaram o BLEU de 56,4 para 75,3 |
| **3** | Corrigi uma **falha estrutural do modelo base**: o T5 não conseguia escrever acentos | 26 tokens de diacríticos acrescentados ao vocabulário (32.100 → 32.126); os acentos passaram a sair corretamente na glosa | `tokenizer.add_special_tokens` + `model.resize_token_embeddings`, retreino e pós-processamento que remove espaços espúrios após diacríticos |
| **4** | Integrei reconhecimento de fala e tradução num **interpretador em tempo real** | 2,2 a 4,2 s por frase, do áudio à glosa (média 3,1 s); WER médio de 11,3% em 10 frases | Google Cloud Speech-to-Text (pt-BR) ligado ao T5 numa arquitetura produtor-consumidor com `threading` e `queue`: uma thread captura o áudio, outra transcreve e traduz |

> **O que o número significa, e o que não significa.** As glosas de referência foram geradas pelo VLibras,
> um tradutor baseado em regras. O BLEU 75,3 mede o quanto o modelo neural concorda com esse tradutor, não
> com intérpretes humanos. Na prática, o projeto é uma **destilação de um sistema por regras para um modelo
> neural compacto**: a mesma saída, 6,4× mais rápida e pronta para rodar em fluxo contínuo. A validação com
> pessoas surdas ficou como próximo passo declarado.

---

## Por que o problema importa

O Brasil tem cerca de **9,7 milhões de pessoas com deficiência auditiva**, 2,1 milhões delas com perda severa
(IBGE, 2010). No ensino superior faltam intérpretes de Libras, e pedir um pela esfera federal envolve uma
burocracia que não acompanha a agenda de aulas, palestras e eventos. A pandemia deixou isso evidente quando
os eventos universitários passaram a ser remotos.

A Libras tem gramática própria: não é português sinalizado. A **glosa** é a representação escrita dessa
estrutura (`"Isto é couro puro"` → `ISTO SER COURO PURO`) e é a entrada dos avatares 3D que sinalizam o texto.
Traduzir português para glosa em tempo real é o elo entre a fala de um professor e um intérprete virtual: um
problema de **sequência para sequência com restrição de latência**.

---

## Resultados

### Evolução dos modelos (BLEU em 999 frases)

| Teste | Modelo de partida | Pares de treino | Mudança principal | BLEU |
|---|---|---|---|---|
| 1 | Helsinki-NLP/opus-mt-tc-big-en-pt | 30.000 | modelo já treinado para tradução | 18,8 |
| 2 | T5-small | 30.000 | modelo genérico texto para texto | 56,4 |
| 3 | Modelo 1 | 120.000 | diacríticos no tokenizador, 20 épocas | 70,3 |
| 4 | Modelo 2 | 60.000 | diacríticos, 35 épocas | 73,8 |
| 5 | Modelo 3 | 120.000 | glosa mais extensa | 69,9 |
| 6 | Modelo 4 | 22.000 | glosa menor, 35 épocas | 71,0 |
| **7** | **Modelo 5 (final)** | **91.995** | **corpus novo e revisado, 20 épocas, a partir do Modelo 2** | **75,3** |

Duas leituras guiaram as decisões:

- **Um modelo especializado em tradução perdeu para um modelo genérico.** O Helsinki-NLP, pré-treinado para
  traduzir, ficou em 18,8; o T5-small, genérico, chegou a 56,4 com os mesmos 30 mil pares. A glosa não é
  outra língua natural, é uma reescrita estrutural do próprio português, e o formato texto para texto do T5
  se adaptou melhor a isso.
- **Mais dados não garantiram BLEU maior.** Os dois treinos com 120 mil pares (70,3 e 69,9) ficaram abaixo do
  treino com 60 mil (73,8) e do final com 91.995 (75,3). O que pesou foi a qualidade do corpus revisado e
  partir do melhor checkpoint anterior, não o volume bruto.

### Velocidade contra o VLibras (999 frases)

| Método | Tempo total | Por frase |
|---|---|---|
| **Modelo T5 (este trabalho)** | **209 s** | **0,21 s** |
| VLibras (`vlibras-translate` 1.1.10) | 1.335,2 s | 1,34 s |

### Interpretador simultâneo: onde está a latência

| Frase | Transcrição (s) | Tradução (s) | Total (s) |
|---|---|---|---|
| 1 | 3,33 | 0,91 | 4,24 |
| 2 | 2,41 | 0,87 | 3,28 |
| 3 | 1,90 | 0,88 | 2,78 |
| 4 | 2,40 | 0,63 | 3,03 |
| 5 | 1,40 | 0,76 | 2,16 |
| **Média** | **2,29** | **0,81** | **3,10** |

**74% do tempo está na transcrição, não na tradução.** O modelo de NLP já responde em menos de 1 s, então o
próximo ganho de latência vem do reconhecimento de fala, que nos artigos era feito por uma API em nuvem
(ver *Speech-to-Text: o que foi avaliado e o que está no código*).

Exemplo real, com um trecho de livro lido em voz alta e processado pelo sistema:

| Fala | Transcrição | Glosa gerada pelo modelo |
|---|---|---|
| Como uma tendência quase natural de todas as pessoas buscarem auxílio. | como uma tendência quase natural de todas as pessoas buscarem auxílio | `COMO 1 TENDÊNCIA QUASE NATURAL TODO PESSOA BUSCAR AUXÍLIO` |
| Existe a dor, a solidão... | existe a dor da Solidão | `EXISTIR DOR SOLIDÃO` |

### Reconhecimento de fala (WER)

10 frases gravadas com headset em ambiente silencioso, uma vez cada. Cinco saíram perfeitas (WER 0), e o WER
médio foi **11,3%**. Antes do cálculo, referência e hipótese passam para minúsculas, porque o WER puro conta
ponto final e maiúscula inicial como erro de palavra (uma frase correta sem ponto final marcava 16%).

---

## Arquitetura e pipeline

```
                       ┌──────────────────── construção do dataset ────────────────────┐
 AC/DC (Linguateca) ──►│ limpeza, remoção de itens sem valor para a frase,             │
 Wikipédia/Wikidata ──►│ corte em 42 caracteres (evita truncamento na tokenização)     │
                       │        │                                                      │
                       │        ▼  vlibras-translate (tradutor por regras)             │
                       │  CSV  pt │ glosa  ──►  JSON {"id", "translation": {"pt","lb"}} │
                       └──────────────────────────────┬────────────────────────────────┘
                                                      ▼
                   91.995 pares  ──►  treino 73.596 (80%) │ validação 18.399 (20%)
                                                      │
              tokenizador T5 + 26 tokens de diacríticos (Ã, Ç, Í, Õ, Ú...) → 32.126 tokens
                                                      │  prefixo: "translate Portuguese to LIBRAS: "
                                                      ▼
        T5-small (encoder-decoder, 6+6 camadas, d_model 512, 8 cabeças, ~60 M parâmetros)
          Seq2SeqTrainer · lr 2e-5 com decaimento linear · batch 16 · 20 épocas · 92.000 passos
          avaliação por época com geração (BLEU via sacreBLEU) · RTX 2080 Ti
                                                      │
                                                      ▼
                          pós-processamento: remove espaço após diacrítico, caixa alta
                                                      │
 ┌────────────────────────── interpretador em tempo real (artigos) ─────────────────────────┐
 │ thread 1: microfone, trechos de fala (~3 s, início/fim detectados) ──► fila de áudio      │
 │ thread 2: Google Cloud Speech-to-Text (pt-BR) ──► T5 ──► pós-processamento ──► glosa      │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
   adaptação no repositório: faster-whisper local, 3 threads (grava │ transcreve │ trata texto)
```

---

## Decisões de engenharia que valem a leitura

**O tokenizador era o gargalo, não o modelo.** O vocabulário SentencePiece do T5 foi construído
principalmente em inglês e não tinha tokens para vários diacríticos do português. O primeiro modelo acertava
a estrutura da glosa, mas não conseguia escrever os acentos. Em vez de trocar de modelo, acrescentei ao
tokenizador os 26 tokens que faltavam (maiúsculas e minúsculas), redimensionei a matriz de embeddings e
retreinei. Sobraram espaços espúrios depois dos acentos, e esses foram resolvidos com uma função de
pós-processamento, não com mais treino.

**Avaliação em dois níveis, e a diferença entre eles.** No conjunto de validação (18.399 pares, mesma
distribuição do treino), o Modelo 5 chega a **BLEU 92,4**. Nas 999 frases do teste comparativo, o valor é
**75,3**. Essa distância de 17 pontos mostra o tamanho real do problema de generalização para frases novas,
e por isso o número reportado é o 75,3. A curva de validação também mostrou retorno decrescente: as 20 épocas
do treino final renderam só +0,8 de BLEU (91,6 → 92,4), com platô a partir da época 12.

**Corpus curto por desenho.** As frases foram cortadas em 42 caracteres, seguindo Veríssimo et al. (2019).
Frases curtas cabem inteiras na janela do tokenizador, sem truncamento silencioso, e combinam com o caso de
uso, que recebe a fala em blocos de 3 segundos.

**Concorrência para não perder fala.** Gravar, transcrever e traduzir em sequência faria o sistema ficar surdo
enquanto processa. Na versão dos artigos, uma thread captura a fala e a coloca numa fila, e outra consome a
fila, transcreve e traduz: a gravação nunca espera a tradução. A adaptação deste repositório separa o
tratamento do texto numa terceira thread e, quando uma palavra é cortada na fronteira entre dois blocos de
áudio, usa a distância de edição entre o fim de um bloco e o começo do outro para decidir se as duas metades
são a mesma palavra.

**Speech-to-Text: o que foi avaliado e o que está no código.** O sistema descrito nos artigos e no TCC usa a
API **Google Cloud Speech-to-Text** (pt-BR), chamada pela biblioteca `SpeechRecognition`, com detecção
automática de início e fim da fala. Todos os números de WER e de latência deste README vêm dessa versão. O
`transcrever.py` deste repositório é uma **adaptação** do mesmo módulo: mantém a arquitetura de threads e
filas, mas troca a API pelo **faster-whisper** quantizado em `int8`, que roda em CPU, sem chave de API, sem
custo por minuto e sem mandar o áudio para fora, requisitos reais para uso em sala de aula. A adaptação não
foi avaliada com as mesmas frases, então os números dos artigos não devem ser lidos como medidas dela.

**Treino tolerante a falhas.** O `treinamento_mod.py` retoma do último checkpoint, para cedo quando a métrica
de validação deixa de melhorar e, se a GPU ficar sem memória, reduz o batch pela metade e dobra o acúmulo de
gradiente para manter o batch efetivo.

---

## Stack

**Deep learning e NLP:** PyTorch · Hugging Face Transformers (`T5ForConditionalGeneration`,
`Seq2SeqTrainer`, `DataCollatorForSeq2Seq`) · Datasets · Evaluate · SentencePiece
**Métricas:** BLEU (sacreBLEU) · exact match · WER
**Fala:** Google Cloud Speech-to-Text + SpeechRecognition (versão dos artigos) · faster-whisper (adaptação deste repositório) · sounddevice
**Dados:** Pandas · NLTK · vlibras-translate · JSON/CSV
**Engenharia:** threading · queue · Linux (Ubuntu 22.04) · Git · LaTeX
**Hardware de treino:** Intel i9-9900K · 32 GB RAM · NVIDIA RTX 2080 Ti (11 GB)

---

## Estrutura do repositório

```
NLP-PT-BR-LIBRAS/
├── treinamento_mod.py   fine-tuning do T5: carga do JSON, tokenizador com diacríticos,
│                        Seq2SeqTrainer, BLEU/exact match, checkpoints e retomada
├── Teste_sentenca.py    inferência interativa: digita uma frase em português e recebe a glosa
└── transcrever.py       Speech-to-Text contínuo (microfone) ou de arquivo; adaptação com faster-whisper
                         do módulo avaliado nos artigos (Google Cloud Speech-to-Text)
```

---

## Antes de rodar: o que alterar

| Arquivo | Campo | O que colocar |
|---|---|---|
| `treinamento_mod.py` | `DATASET_PATH` | JSON do corpus (formato abaixo) |
| `treinamento_mod.py` | `OUTPUT_DIR` | pasta onde o modelo e os checkpoints serão salvos |
| `treinamento_mod.py` | `MODEL_CHECKPOINT` | `t5-small` para treinar do zero, ou a pasta de um modelo já ajustado para continuar o treino |
| `Teste_sentenca.py` | `MODEL_DIR` | pasta do modelo gerado pelo treinamento (`OUTPUT_DIR/final_model`) |

O modelo é reproduzido treinando com o script: não há pesos para baixar. O corpus segue o formato abaixo e
pode ser montado como descrito em *Arquitetura e pipeline* (frases curtas em português, glosas geradas pelo
`vlibras-translate`):

```json
[
  {"id": "0", "translation": {"pt": "Isto é couro puro", "lb": "ISTO SER COURO PURO"}}
]
```

Os hiperparâmetros do `treinamento_mod.py` (lr 1e-4, batch 4, 10 épocas, divisão 90/10, early stopping) são
de uma revisão posterior do script. O **Modelo 5**, que gerou os resultados acima, foi treinado com:

| Parâmetro | Valor |
|---|---|
| Ponto de partida | Modelo 2 (T5-small já ajustado, com diacríticos) |
| Taxa de aprendizado | 2e-5, decaimento linear até 0 |
| Batch | 16 |
| Épocas | 20 (92.000 passos) |
| Weight decay | 0,01 |
| Divisão | 80% treino / 20% validação |
| Avaliação | a cada época, com geração (`predict_with_generate`) |
| Tamanho máximo | 128 tokens |
| Transformers | 4.36.1 |

---

## Reprodução

### 1. Ambiente

```bash
git clone https://github.com/JordanZitzke/NLP-PT-BR-LIBRAS.git
cd NLP-PT-BR-LIBRAS

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install torch transformers datasets evaluate sacrebleu sentencepiece \
            faster-whisper sounddevice numpy nltk tqdm
```

### 2. Treinamento

```bash
python treinamento_mod.py
```

O script divide o corpus com semente 42, filtra frases longas, tokeniza com o prefixo
`translate Portuguese to LIBRAS: `, treina e salva o melhor modelo (por exact match na validação) em
`OUTPUT_DIR/final_model`. Se o treino for interrompido, rodar de novo retoma do último checkpoint.

### 3. Tradução de texto

```bash
python Teste_sentenca.py
```

```
Digite um texto em português (ou 'sair' para encerrar): Contra o Homem Com a Pistola de Ouro
LIBRAS: CONTRA HOMEM COM PISTOLA OURO
```

### 4. Transcrição de fala

```bash
python transcrever.py                                   # microfone, tempo real
python transcrever.py --file aula.wav --model small     # arquivo de áudio
python transcrever.py --model base --device cuda        # GPU
```

Modelos Whisper disponíveis: `tiny`, `base`, `small`, `medium`, `large`.

---

## Limitações declaradas

- **As referências são sintéticas.** As glosas vêm do VLibras, um tradutor por regras. O modelo herda os
  acertos e os erros dele, e o BLEU mede concordância com o VLibras, não com intérpretes humanos.
- **BLEU não é taxa de acerto.** Ele mede sobreposição de n-gramas com a referência, e uma glosa correta com
  outra ordem perde pontos. Glosas têm mais de uma forma válida, e não houve avaliação humana com surdos.
- **Vocabulário raro e números ainda falham.** Nos exemplos do TCC aparecem `TRAXER` (trazer), `PACACOTE`
  (pacote) e `508225` no lugar de `50825`, erros típicos de subpalavra em termos pouco vistos no treino.
- **Avaliação de fala pequena.** O WER foi medido em 10 frases, com um locutor e sem ruído. Não representa
  uma sala de aula real.
- **Tradução frase a frase.** Cada bloco de 3 s é traduzido sem o contexto do anterior.

**Próximos passos:** corpus com glosas validadas por intérpretes, avaliação com estudantes surdos, contexto
entre blocos de fala e streaming no reconhecimento de fala, onde estão 74% da latência.

---

## Publicações

- BRONGAR, A. F.; PINHO, J. Z.; VICARI, R.; SIMAS, G. M.; BARWALDT, R. **Improving Translation from
  Portuguese to Brazilian Sign Language with Speech-to-Text Integration through Natural Language
  Processing.** IEEE. [IEEE Xplore](https://ieeexplore.ieee.org/document/10892852)
- BRONGAR, A. F.; PINHO, J. Z.; SIMAS, G. M.; BARWALDT, R. **Enhancing Education for Deaf People: A
  Systematic Review of NLP Strategies for Automatic Translation From Portuguese to Brazilian Sign
  Language.** IEEE. [IEEE Xplore](https://ieeexplore.ieee.org/document/10892982). Revisão sistemática:
  292 artigos recuperados em seis bases, 14 selecionados para leitura integral.

---

## Autores

**Jordan Zitzke Pinho**, Mestre em Engenharia de Computação (FURG, 2026)
**Andrew Flores Brongar**, coautor do TCC e dos artigos

Orientação: Profª Dra. Regina Barwaldt · Coorientação: Profª Dra. Gisele Moraes Simas. Grupo de Pesquisa em
Informática na Educação, Centro de Ciências Computacionais (C3), FURG.

> BRONGAR, A. F.; PINHO, J. Z. **Interpretação Simultânea de Áudio em Português para Língua Brasileira de
> Sinais Utilizando Transformers.** Trabalho de Conclusão de Curso (Engenharia de Computação),
> Universidade Federal do Rio Grande, 2024.
