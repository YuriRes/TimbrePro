"""Calibração da entrada ao vivo: leva a guitarra ao mesmo nível do DI do treino.

O dataset foi gerado com DI em RMS ativo de −20 dBFS (prepare.TARGET_DB). O overdrive aplica o
pré-ganho sobre a amplitude que chega, então uma guitarra entrando 15 dB mais baixa soaria bem
mais limpa que o `drive_gain` previsto. O `calibrate` grava 10 s tocando, mede o RMS ativo e
sugere o ganho de entrada; o `live` aplica esse ganho antes da cadeia.
"""

import json
from pathlib import Path

import numpy as np

from timbrepro.params import SAMPLE_RATE
from timbrepro.prepare import CEILING_DB, TARGET_DB, active_rms_db

ARQUIVO = Path("data/calibracao.json")
DURACAO_S = 10


def sugere_ganho(audio, alvo_db=TARGET_DB, teto_db=CEILING_DB):
    """Ganho em dB que leva o RMS ativo a `alvo_db`, limitado para o pico não passar de `teto_db`.

    Devolve (ganho_db, rms_db, pico_db). Sem som nenhum, levanta ValueError.
    """
    audio = np.asarray(audio, dtype=np.float64)
    rms = active_rms_db(audio)
    if not np.isfinite(rms):
        raise ValueError("nenhum som acima do gate: confira o cabo e o ganho da interface")
    pico = 20 * np.log10(max(np.abs(audio).max(), 1e-12))
    ganho = min(alvo_db - rms, teto_db - pico)
    return float(ganho), float(rms), float(pico)


def grava(device=None, duracao_s=DURACAO_S, sr=SAMPLE_RATE):
    """Grava `duracao_s` segundos da entrada (canal 1)."""
    import sounddevice as sd

    audio = sd.rec(int(duracao_s * sr), samplerate=sr, channels=1, device=device, dtype="float32")
    sd.wait()
    return audio[:, 0]


def salva(ganho_db, caminho=ARQUIVO, **extra):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps({"ganho_db": round(ganho_db, 2), **extra}, indent=2),
                       encoding="utf-8")


def ganho_salvo(caminho=ARQUIVO):
    """Ganho gravado pelo último `calibrate`, ou 0 dB se não houver."""
    caminho = Path(caminho)
    if not caminho.exists():
        return 0.0
    return float(json.loads(caminho.read_text(encoding="utf-8"))["ganho_db"])
