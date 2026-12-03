# TimbrePro

Pedaleira de guitarra em software que roda em tempo real e tem o timbre ajustado por IA. O
guitarrista escolhe uma música ("quero soar como a guitarra desta faixa"), a IA estima os
parâmetros dos efeitos em poucos segundos, e a partir daí ele toca ao vivo com esse preset.

## Como funciona

O sistema tem duas partes independentes, e só a primeira precisa ser rápida:

- **Motor DSP em tempo real:** uma cadeia própria de 4 efeitos (overdrive, EQ, delay, reverb)
  processando o áudio da guitarra em blocos, com meta de latência abaixo de 15 ms.
- **Módulo de IA offline:** uma CNN que olha o espectrograma mel de um trecho de guitarra e prevê
  os parâmetros da cadeia (10 contínuos e se o delay e o reverb estão ligados). A IA só escreve um preset JSON; o som ao vivo continua todo no motor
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

A ordem é a de uma pedaleira típica. Os 11 parâmetros, normalizados de 0 a 1, formam o preset
([params.py](timbrepro/params.py)). Desde o Checkpoint 3 a rede prevê 12 saídas
([saidas.py](timbrepro/saidas.py)): os 10 parâmetros sem o `drive_level` (o volume não aparece no
espectrograma normalizado; no preset ele fica em 0,5) e as chaves `delay_on` e `reverb_on`.

| Ordem | Efeito | Técnica | Parâmetros |
| ----- | ------ | ------- | ---------- |
| 1 | Overdrive | Pré-ganho, `tanh` assimétrico, passa-baixas de tom | `drive_gain`, `drive_tone`, `drive_level` |
| 2 | EQ de 3 bandas | Biquads: low shelf, peaking, high shelf (0,5 = 0 dB) | `eq_low`, `eq_mid`, `eq_high` |
| 3 | Delay | Buffer circular, realimentação filtrada | `delay_time`, `delay_feedback`, `delay_mix` |
| 4 | Reverb | Freeverb: 8 pentes e 4 passa-tudo | `reverb_size`, `reverb_mix` |

O modelo só reproduz timbres alcançáveis por esta cadeia: amplificadores reais e outros pedais
ficam fora, e o objetivo é a melhor aproximação possível com os nossos efeitos.

## O que está pronto

Todo o fluxo ponta a ponta existe e está testado (138 testes automatizados).

- [x] **Motor DSP:** os 4 efeitos em blocos, troca de parâmetros sem clique, presets JSON trocados
      com o áudio rodando, render offline e stream ao vivo usando a mesma cadeia
- [x] **Dataset com DI real** (Checkpoint 2): Guitar-TECHS e IDMT-SMT-Guitar, normalizados a
      −20 dBFS de RMS ativo, divididos por grupo em `train`, `val`, `test_in` e `test_out`
      (guitarras que o treino não vê)
- [x] **Modelos:** CNN de 5 blocos e ResNet-18, com chaves liga/desliga para delay e reverb
- [x] **Degradação do treino** (Checkpoint 3): sala curta, corte de graves e ruído fraco, para a
      rede não confundir a ambiência da gravação e o stem do Demucs com os nossos efeitos
- [x] **Validação com pedais reais** do EGFxSet (`validate-real`)
- [x] **`match`:** da música ao preset, com separação da guitarra pelo Demucs
- [x] **Calibração da entrada ao vivo** (`calibrate`) e ganho de entrada no `live`
- [x] **Avaliação do checkpoint em um comando** (`avalia-cp3`), com resultados em `results/`
- [x] **Medição de latência** por loopback (cabo da saída na entrada)

## O que falta

- [ ] Latência de ponta a ponta com interface ASIO abaixo de 15 ms (medição do Checkpoint 3)
- [ ] Teste de escuta maior, com mais músicas e ouvintes
- [ ] Degradar o treino com stems reais do Demucs, no lugar da aproximação sintética
- [ ] Um modelo simples de amplificador na cadeia
- [ ] (Opcional) Refinamento do preset previsto por busca, comparando o som renderizado com a
      referência

Os dados (`data/`), os modelos (`checkpoints/`) e os áudios de avaliação ficam fora do GitHub, por
tamanho e licença. O estado do projeto e o passo a passo para continuar em outro computador estão
em [docs/superpowers/](docs/superpowers/).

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

Com o DI das fontes públicas já baixado e extraído (veja
[o plano do dataset](docs/superpowers/plans/2026-11-26-dataset-final.md)):

```powershell
# 1. DI normalizado e manifesto, uma vez por fonte; depois a divisão em partições.
python -m timbrepro prepare --source guitar-techs --raw data/raw/guitar-techs
python -m timbrepro prepare --source idmt --raw data/raw/idmt
python -m timbrepro split

# 2. Dataset com degradação no treino (cerca de 1 h com 4 workers).
python -m timbrepro dataset --manifest data/manifest.csv --out data/dataset --count 16000 --eval-count 2000 --workers 4 --ambience 0.3 --lowcut 0.3 --noise 0.2

# 3. Treino. Com GPU NVIDIA, instale o PyTorch com CUDA (pytorch.org) antes.
python -m timbrepro train --data data/dataset --out checkpoints --loader-workers 2

# 4. Da música ao preset (grava presets/<nome da música>.json).
python -m timbrepro match musica.wav
python -m timbrepro match guitarra.wav --no-separate   # áudio já isolado, sem Demucs

# 5. Avaliação completa: erro, pedais reais do EGFxSet, músicas e áudios do teste de escuta.
python -m timbrepro avalia-cp3 --model checkpoints/cnn.pt --musicas data/musicas --di-escuta <um DI> --data data/dataset
```

Opções úteis do `dataset`: `--overwrite` apaga shards antigos da pasta (sem ele, a pasta ocupada
é recusada), `--shard-size` define os exemplos por shard (o treino exige ao menos 3 shards) e
`--save-audio N` grava os N primeiros exemplos em wav.

**Treino no Colab.** Suba `data/dataset` para o Google Drive em `MeuDrive/TimbrePro/data/dataset`,
abra [notebooks/treino_colab.ipynb](notebooks/treino_colab.ipynb) no Colab com GPU e rode as
células (pule a de gerar o dataset). O checkpoint fica em `MeuDrive/TimbrePro/checkpoints/cnn.pt`;
copie-o para a pasta `checkpoints/` do projeto.

### Tocar ao vivo

A guitarra vai na **entrada 1** da interface de áudio. Calibre uma vez por montagem: o `calibrate`
grava 10 s tocando e guarda em `data/calibracao.json` o ganho que leva a guitarra ao nível do DI do
treino; o `live` usa esse ganho sozinho.

```powershell
python -m sounddevice                                          # lista os dispositivos
python -m timbrepro calibrate --device 12                      # ganho de entrada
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
  saidas.py     o que a rede prevê (12 saídas) e a conversão para preset
  model.py      CNN, ResNet-18, perda e carregamento do checkpoint (também os do CP2)
  train.py      treino e linhas de base
  match.py      da música ao preset
  evaluate.py   avaliação pelo som
  latency.py    medição de latência por loopback
  calibracao.py ganho de entrada ao vivo
  prepare.py    DI das fontes públicas e manifesto
  splits.py     divisão em partições
  validate_real.py  validação com os pedais do EGFxSet
  cp3.py        avaliação do checkpoint em um comando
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
