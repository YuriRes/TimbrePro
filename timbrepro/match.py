"""Da música ao preset: isola a guitarra, escolhe os trechos mais fortes e prevê os parâmetros.

Sem torch aqui: o modelo chega como um callable numpy (ver model.load_predictor).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from timbrepro.audio import read_mono
from timbrepro.dataset import CLIP_S, normalize_peak
from timbrepro.features import log_mel
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE
from timbrepro.saidas import CHAVES, IDX_CHAVES, para_params

DEMUCS_MODEL = "htdemucs_6s"  # o único do Demucs que separa a guitarra


def separate_guitar(path, work_dir):
    """Roda o Demucs e devolve só o stem da guitarra, em mono.

    Se o stem já existe em `work_dir` (de uma execução anterior), reaproveita: o Demucs leva
    minutos por música e o resultado não muda entre modelos.
    """
    path, work_dir = Path(path), Path(work_dir)
    stem = work_dir / DEMUCS_MODEL / path.stem / "guitar.wav"
    if stem.exists():
        return read_mono(stem)
    subprocess.run([sys.executable, "-m", "demucs", "-n", DEMUCS_MODEL, "--two-stems", "guitar",
                    "-o", str(work_dir), str(path)], check=True)
    return read_mono(stem)


def pick_windows(audio, n=8, sr=SAMPLE_RATE):
    """As `n` janelas de 3 s (sem sobreposição) de maior RMS, na ordem do tempo.

    Os trechos mais fortes são onde a guitarra está tocando; silêncio não diz nada do timbre.
    """
    size = CLIP_S * sr
    if len(audio) < size:
        audio = np.pad(audio, (0, size - len(audio)))
    windows = [audio[i:i + size] for i in range(0, len(audio) - size + 1, size)]
    rms = [np.sqrt(np.mean(w ** 2)) for w in windows]
    best = sorted(np.argsort(rms)[::-1][:n])
    return [windows[i] for i in best]


def predict_params(model, stats, windows, detalhes=False):
    """Preset (11,) a partir das previsões do modelo nas janelas, pela mediana por saída.

    Cada janela leva o mesmo pico do treino: o mel é em dB absolutos, então o volume da música
    deslocaria a entrada inteira. Num modelo com chaves liga/desliga (`model.saidas`), o mix do
    delay e do reverb vira 0 quando a mediana da probabilidade de ligado fica abaixo de 0,5.
    Com `detalhes`, devolve também {chave: probabilidade} (vazio num modelo do CP2).
    """
    mels = np.stack([log_mel(normalize_peak(w)) for w in windows])[:, None].astype(np.float32)
    mels = ((mels - stats["mean"]) / stats["std"]).astype(np.float32)
    saidas = getattr(model, "saidas", None)
    if saidas is None:
        params, probs = np.median(np.asarray(model(mels), dtype=np.float64), axis=0), {}
    else:
        mediana = np.median(np.asarray(saidas(mels), dtype=np.float64), axis=0)
        params = para_params(mediana[None], gate=True)[0]
        probs = {n: float(mediana[i]) for n, i in zip(CHAVES, IDX_CHAVES)}
    return (params, probs) if detalhes else params


def write_preset(params, path, name):
    """Grava o preset JSON, com os valores em [0, 1] e 3 casas decimais."""
    values = np.round(np.clip(params, 0, 1), 3)
    data = {"name": name, "params": {k: float(v) for k, v in zip(PARAM_NAMES, values)}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
