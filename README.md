# TimbrePro

Pedaleira de guitarra em software que roda em tempo real e tem o timbre ajustado por IA. O
guitarrista escolhe uma música ("quero soar como a guitarra desta faixa"), a IA estima os
parâmetros dos efeitos em poucos segundos, e a partir daí ele toca ao vivo com esse preset.

## Como funciona

O sistema tem duas partes independentes, e só a primeira precisa ser rápida:

- **Motor DSP em tempo real:** uma cadeia própria de 4 efeitos (overdrive, EQ, delay, reverb)
  processando o áudio da guitarra em blocos, com meta de latência abaixo de 15 ms.
- **Módulo de IA offline:** uma CNN que olha o espectrograma mel de um trecho de guitarra e prevê
  os 11 parâmetros da cadeia. A IA só escreve um preset JSON; o som ao vivo continua todo no motor
  DSP.

```text
música ──► Demucs (isola a guitarra) ──► 8 janelas de 3 s mais fortes ──► espectrograma mel
       ──► CNN ──► mediana das 8 previsões ──► preset JSON ──► cadeia de efeitos ao vivo
```

**Como a CNN aprende sem rotulagem manual.** O dataset é gerado pela mesma cadeia de efeitos que
toca ao vivo: trechos de guitarra limpa (DI) são processados com parâmetros sorteados, e o par
(espectrograma do som, parâmetros usados) vira um exemplo de treino. A rede aprende o caminho
inverso, do som para os parâmetros. Como treino e execução usam o mesmo código, o modelo aprende
exatamente os efeitos que vão tocar.

### A cadeia de efeitos

A ordem é a de uma pedaleira típica. Os 11 parâmetros, normalizados de 0 a 1, são o vetor que a
IA prevê ([params.py](timbrepro/params.py)).

| Ordem | Efeito | Técnica | Parâmetros |
| ----- | ------ | ------- | ---------- |
| 1 | Overdrive | Pré-ganho, `tanh` assimétrico, passa-baixas de tom | `drive_gain`, `drive_tone`, `drive_level` |
| 2 | EQ de 3 bandas | Biquads: low shelf, peaking, high shelf (0,5 = 0 dB) | `eq_low`, `eq_mid`, `eq_high` |
| 3 | Delay | Buffer circular, realimentação filtrada | `delay_time`, `delay_feedback`, `delay_mix` |
| 4 | Reverb | Freeverb: 8 pentes e 4 passa-tudo | `reverb_size`, `reverb_mix` |

O modelo só reproduz timbres alcançáveis por esta cadeia: amplificadores reais e outros pedais
ficam fora, e o objetivo é a melhor aproximação possível com os nossos efeitos.

## O que está pronto

Todo o código do fluxo ponta a ponta existe e está testado (80 testes automatizados).

- [x] **Motor DSP:** os 4 efeitos processando em blocos, troca de parâmetros sem clique, presets
      JSON trocados com o áudio rodando, render offline e stream ao vivo usando a mesma cadeia
- [x] **Geração do dataset:** corta os DIs em trechos, sorteia parâmetros, renderiza e grava
      espectrogramas mel em shards `.npz`, em paralelo e de forma reprodutível
- [x] **Modelos:** CNN de 5 blocos e ResNet-18 como comparação, com perda que ignora o tempo do
      delay e o tamanho do reverb quando o efeito está desligado
- [x] **Treino:** divisão 80/10/10, aumento de dados, comparação com duas linhas de base (preset
      médio e preset aleatório) e notebook para treinar no Google Colab
- [x] **`match`:** da música ao preset, com separação da guitarra pelo Demucs
- [x] **Avaliação pelo som:** renderiza o preset previsto e compara com o som de referência
- [x] **Medição de latência** por loopback (cabo da saída na entrada)

## O que falta

O código está pronto, mas ainda não foi alimentado com material real:

- [ ] **Gravar os DIs:** de 10 a 30 minutos de guitarra limpa e variada. Sem eles, o dataset sai
      de um riff sintético, que só serve para testar o fluxo.
- [ ] **Gerar o dataset completo** (20.000 exemplos, cerca de 3 horas num notebook com 4 núcleos)
- [ ] **Treinar com o dataset real** e anotar o erro por parâmetro contra as linhas de base
- [ ] **Rodar o `match` em músicas reais** e tocar com o preset ao vivo
- [ ] **Medir a latência de ponta a ponta** com uma interface de áudio ASIO e chegar a menos de 15 ms
- [ ] **Teste de escuta** comparando preset previsto, preset médio e a música original
- [ ] (Opcional) Refinamento do preset previsto por busca, comparando o som renderizado com a
      referência

## Como executar

Requer Python 3.10 ou mais novo. Todos os comandos rodam a partir da raiz do repositório.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

O `requirements.txt` inclui o PyTorch e o Demucs, que são downloads grandes. Para só tocar e
renderizar, bastam `numpy`, `scipy`, `soundfile` e `sounddevice`.

### Teste rápido, sem gravações (cerca de 15 minutos)

Passa por todo o fluxo com o riff sintético. O preset resultante não tem valor; serve para
conferir que tudo roda.

```powershell
python -m timbrepro dataset --out data/teste --count 300 --shard-size 100 --overwrite
python -m timbrepro train --data data/teste --out checkpoints/teste --epochs 2
python -m timbrepro render --output data/teste.wav
python -m timbrepro match data/teste.wav --no-separate --model checkpoints/teste/cnn.pt --output presets/teste.json
```

### Fluxo completo

```powershell
# 1. Coloque os DIs (wav ou flac, de preferência 48 kHz) em data/di/ e gere um piloto para ouvir.
python -m timbrepro dataset --di-dir data/di --out data/piloto --count 300 --shard-size 100 --save-audio 5 --overwrite

# 2. Gere o dataset completo (vai para data/dataset/).
python -m timbrepro dataset --di-dir data/di --count 20000 --workers 4

# 3. Treine. No CPU leva horas; o Colab com GPU é bem mais rápido (veja abaixo).
python -m timbrepro train --data data/dataset --out checkpoints

# 4. Confira a qualidade: o "previsto" precisa ficar abaixo de "media" e "aleatorio".
python -m timbrepro evaluate --di-dir data/di

# 5. Da música ao preset (grava presets/<nome da música>.json).
python -m timbrepro match musica.wav
python -m timbrepro match guitarra.wav --no-separate   # áudio já isolado, sem Demucs
```

Opções úteis do `dataset`: `--overwrite` apaga shards antigos da pasta (sem ele, a pasta ocupada
é recusada), `--shard-size` define os exemplos por shard (o treino exige ao menos 3 shards) e
`--save-audio N` grava os N primeiros exemplos em wav.

**Treino no Colab.** Suba `data/dataset` para o Google Drive em `MeuDrive/TimbrePro/data/dataset`,
abra [notebooks/treino_colab.ipynb](notebooks/treino_colab.ipynb) no Colab com GPU e rode as
células (pule a de gerar o dataset). O checkpoint fica em `MeuDrive/TimbrePro/checkpoints/cnn.pt`;
copie-o para a pasta `checkpoints/` do projeto.

### Tocar ao vivo

A guitarra vai na **entrada 1** da interface de áudio.

```powershell
python -m sounddevice                                          # lista os dispositivos
python -m timbrepro live --preset presets/crunch.json --device 12,10   # entrada,saída
python -m timbrepro live --device 12,10 --bypass               # passthrough, sem efeitos
python -m timbrepro match musica.wav --live --device 12,10     # prevê o preset e já toca
python -m timbrepro latency --device 12,10                     # latência, com cabo de loopback
```

Com o modo ao vivo aberto, digite o caminho de outro preset no terminal para trocar. No Windows, a
menor latência vem do ASIO, que fica desligado por padrão; ligue antes de listar os dispositivos
com `$env:SD_ENABLE_ASIO = "1"`.

### Outros comandos

```powershell
python -m timbrepro render --preset presets/lead.json --output lead.wav   # aplica um preset a um áudio
python -m timbrepro bench                                                 # tempo de processamento por bloco
python -m pytest                                                          # testes
```

## Estrutura

```text
timbrepro/
  params.py     os 11 parâmetros e a leitura de presets
  effects.py    os 4 efeitos
  chain.py      a cadeia completa e a suavização de parâmetros
  live.py       stream em tempo real
  synth.py      guitarra sintética, para testar sem gravações
  audio.py      leitura de áudio em mono a 48 kHz
  features.py   espectrograma mel em numpy
  dataset.py    geração do dataset
  model.py      CNN, ResNet-18, perda ponderada e carregamento do checkpoint
  train.py      treino e linhas de base
  match.py      da música ao preset
  evaluate.py   avaliação pelo som
  latency.py    medição de latência por loopback
  __main__.py   linha de comando
notebooks/      treino no Google Colab
presets/        presets JSON
tests/          testes
```

## Primeiras medições

Medido num notebook com Windows 11, sem otimização nem prioridade de tempo real. Os números variam
bastante entre execuções; rode `bench` na sua máquina.

| Bloco | Limite por bloco | Média | p99 | Pior bloco |
| ----- | ---------------- | ----- | --- | ---------- |
| 256 amostras | 5,33 ms | 0,5 a 1,2 ms | 1,9 a 3,8 ms | 3,7 a 6,3 ms |
| 128 amostras | 2,67 ms | 0,5 a 1,9 ms | 2,0 a 7,2 ms | 3,3 a 13,7 ms |

- **O padrão é 256 amostras:** com 128, o p99 às vezes passa do limite.
- **A latência ainda está longe da meta:** o áudio onboard (Realtek) reportou 112 ms em MME e 49 ms
  em WASAPI, com 256 amostras. Esses valores vêm do driver, não de um loopback; a meta de 15 ms
  depende de uma interface com ASIO.
- **Geração do dataset:** cerca de 1,9 exemplo por segundo com 4 workers.
