# Checkpoint 3: mudanças no modelo e roteiro de retreino (entrega 04/12/2026)

> **Para quem continuar:** este é o passo 2 do plano do CP3 (PDCA do CP2 e cronograma no documento
> do projeto). Aqui estão o que mudou no código e os comandos, na ordem, para rodar na máquina com
> os dados (`data/` não está no GitHub).

## O que mudou no código

| Mudança | Por quê (do PDCA do CP2) | Onde |
| --- | --- | --- |
| A rede não prevê mais o `drive_level` | O trecho é normalizado para pico 0,9 antes do mel, então o volume do overdrive não aparece no que a rede vê | `saidas.py`, `model.py`; `match --drive-level` (padrão 0,5) |
| Saídas liga/desliga `delay_on` e `reverb_on` (BCE) | O modelo deixava sempre "um pouco" de reverb ligado em música real | `saidas.py`, `model.py`, `train.py`, `match.py` |
| Degradação do treino: sala curta, corte de graves, ruído fraco | O treino só via DI seco; música real tem ambiência e o stem do Demucs perde grave | `dataset.py` (`--ambience`, `--lowcut`, `--noise`) |
| Partição `test_degradado` | Mede o efeito da degradação em trechos do `test_in` | `dataset.py`, `train.py` |
| `calibrate` e `live --input-gain-db` (Task 7) | A guitarra ao vivo precisa entrar no nível do DI do treino (−20 dBFS de RMS ativo) | `calibracao.py`, `live.py` |
| `avalia-cp3` | Junta erro, EGFxSet, músicas e áudios do teste de escuta num `results/cp3.json` versionado | `cp3.py` |
| `match` reaproveita o stem do Demucs já separado | Rodar dois modelos nas mesmas músicas sem separar de novo | `match.py` |

As 12 saídas da rede são os 10 parâmetros contínuos (os 11 sem `drive_level`) e as 2 chaves.
Os shards continuam guardando os 11 parâmetros do render, então **o dataset do CP2 serve para
treinar o modelo novo** (só sem a degradação). Checkpoints do CP2 continuam carregando para
comparação (`predict.legado`).

**Comparação com os números do CP2:** no `cnn_mae.json` novo, `delay_mix` e `reverb_mix` só contam
quando o efeito está ligado, e `delay_on`/`reverb_on` são taxa de erro (1 − acurácia). Os outros 8
parâmetros contínuos são medidos como antes.

## Roteiro (antecipado: tudo até quinta, 03/12)

Hoje à noite (quarta): passos 0 a 4, com o 2 e o 3 em terminais separados e o 4 encadeado depois
do 3 para rodar de madrugada. Quinta de manhã: passos 5 e 6. Quinta à tarde: passo 7 e relatório.

### 0. Guardar o modelo do CP2 (antes de tudo)

```powershell
mkdir checkpoints_cp2
copy checkpoints\*.pt checkpoints_cp2\
copy checkpoints\*_mae.json checkpoints_cp2\
```

### 1. Aplicar o código e rodar os testes

```powershell
git fetch origin
git checkout -b cp3-modelo origin/main
git am caminho\para\cp3-modelo.patch
python -m pytest -q          # 138 testes
```

### 2. Treino rápido no dataset do CP2 (só A e B), enquanto o dataset novo não fica pronto

```powershell
python -m timbrepro train --data data/dataset --out checkpoints/cp3_sem_degradacao --loader-workers 2
```

Serve de plano B e mostra o efeito das chaves sozinhas.

### 3. Dataset novo, com degradação (cerca de 1 h com 4 workers)

```powershell
python -m timbrepro dataset --manifest data/manifest.csv --out data/dataset_cp3 --count 16000 --eval-count 2000 --workers 4 --ambience 0.3 --lowcut 0.3 --noise 0.2 --save-audio 10
```

Ouça 3 ou 4 dos `data/dataset_cp3/train/audio/exemplo_*.wav` antes de treinar: a sala deve soar
como gravação de quarto, não como reverb grande. Plano B se passar das 10h: `--count 8000`.

### 4. Treino do modelo do CP3

```powershell
python -m timbrepro train --data data/dataset_cp3 --out checkpoints/cp3 --loader-workers 2
```

Se passar das 16h: `--epochs 15`.

### 5. Avaliação completa

```powershell
python -m timbrepro avalia-cp3 --model checkpoints/cp3/cnn.pt --model-cp2 checkpoints_cp2/cnn.pt --mae checkpoints/cp3/cnn_mae.json --egfx data/raw/egfxset --musicas <pasta das 5 músicas> --di-escuta <um DI de test_out, por exemplo do IDMT d4> --data data/dataset_cp3 --out results/cp3.json
```

Grava `results/cp3.json` (vai para o repositório), os presets de cada modelo em
`results/cp3/presets/` e os áudios cegos do teste de escuta em `results/cp3/escuta/`
(`<música>_A.wav`, `_B.wav`, `_C.wav`). A chave fica em `results/cp3/escuta/chave.json`: quem
aplica o teste de escuta não deve abri-la antes.

### 6. Guitarra real (tarde)

```powershell
$env:SD_ENABLE_ASIO = "1"                                # o ASIO fica desligado por padrão
python -m sounddevice                                    # achar o número da interface ASIO
python -m timbrepro calibrate --device <entrada>         # grava data/calibracao.json
python -m timbrepro live --preset results/cp3/presets/cp3/<música>.json --device <entrada>,<saída>
python -m timbrepro latency --device <entrada>,<saída> --block 256 --repeats 10
python -m timbrepro latency --device <entrada>,<saída> --block 128 --repeats 10
python -m timbrepro bench --block 128
```

Anote na aba Latência da planilha do projeto: ganho sugerido pelo `calibrate`, latência média e pior em 128 e 256 amostras, xruns em 5 min
de `live`.

### 7. Teste de escuta (noite)

Para cada música: tocar o trecho original e depois A, B e C; cada ouvinte dá uma nota de 1 a 5 para
"quão parecido com a guitarra da música". Pelo menos 3 ouvintes. As notas vão na aba Escuta da
planilha do projeto; a coluna Preset só é preenchida no fim, com a `chave.json`.

### O que devolver

`results/cp3.json`, a saída do `latency` e do `calibrate`, e a planilha de notas da escuta.
