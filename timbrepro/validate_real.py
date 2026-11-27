"""Validação externa com o EGFxSet: a rede reage na direção certa a pedais de verdade?

O EGFxSet tem cada nota de uma Stratocaster gravada limpa e passada por pedais reais, com o
mesmo caminho de arquivo (<Pedal>/<Captador>/<corda>-<casa>.wav). Para cada par, a rede prevê o
preset da nota limpa e o da nota com pedal; se ela aprendeu algo que vale fora da cadeia
sintética, o parâmetro do efeito correspondente deve subir (drive_gain num overdrive,
delay_mix num delay, reverb_mix num reverb).

Limites: cada pedal tem uma única configuração (o teste mede um ponto só do espaço de cada
pedal), os arquivos têm fade-out de 2 s e os reverbs passam por um amplificador Orange CR-60.
"""

import re
from pathlib import Path

import numpy as np

from timbrepro.audio import read_mono
from timbrepro.dataset import CLIP_S, normalize_peak
from timbrepro.features import log_mel
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE

# pasta do pedal no EGFxSet -> (tipo, parâmetro que deve subir em relação à nota limpa)
PEDAIS = {
    "BluesDriver": ("distorção", "drive_gain"),
    "TubeScreamer": ("distorção", "drive_gain"),
    "RAT": ("distorção", "drive_gain"),
    "Digital Delay": ("delay", "delay_mix"),
    "TapeEcho": ("delay", "delay_mix"),
    "Sweep Echo": ("delay", "delay_mix"),
    "Plate Reverb": ("reverb", "reverb_mix"),
    "Hall Reverb": ("reverb", "reverb_mix"),
    "Spring Reverb": ("reverb", "reverb_mix"),
}


def chave(path):
    """Captador/corda-casa, aceitando o "3.0" que aparece no lugar de "3-0" em algumas pastas."""
    path = Path(path)
    nota = re.sub(r"^(\d+)\.(\d+)$", r"\1-\2", path.stem)
    return f"{path.parent.name}/{nota}"


def pares(raiz, pedal):
    """(limpo, com pedal) para cada nota que existe nas duas pastas, em ordem."""
    def indice(pasta):
        return {chave(p): p for p in (Path(raiz) / pasta).rglob("*.wav")}

    limpo, com = indice("Clean"), indice(pedal)
    return [(limpo[k], com[k]) for k in sorted(limpo.keys() & com.keys())]


def prepara(path, sr=SAMPLE_RATE):
    """Os primeiros 3 s da nota (antes do fade), com pico normalizado como no treino → mel."""
    audio = read_mono(path)[:CLIP_S * sr]
    if len(audio) < CLIP_S * sr:
        audio = np.pad(audio, (0, CLIP_S * sr - len(audio)))
    return log_mel(normalize_peak(audio)).astype(np.float32)


def _preve(predict, stats, paths, lote=64):
    saida = []
    for i in range(0, len(paths), lote):
        mels = np.stack([prepara(p) for p in paths[i:i + lote]])
        mels = (mels - stats["mean"]) / stats["std"]
        saida.append(predict(mels[:, None].astype(np.float32)))
    return np.concatenate(saida)


def valida(predict, stats, raiz, pedais=None, limite=None):
    """Por pedal: fração das notas em que o parâmetro esperado subiu e a mediana das diferenças.

    `limite` usa só as N primeiras notas de cada pedal (para testes rápidos).
    """
    pedais = pedais or PEDAIS
    cache = {}
    resultado = {}
    for pedal, (tipo, param) in pedais.items():
        ps = pares(raiz, pedal)[:limite]
        if not ps:
            continue
        novos = [l for l, _ in ps if l not in cache]
        if novos:
            cache.update(zip(novos, _preve(predict, stats, novos)))
        limpo = np.stack([cache[l] for l, _ in ps])
        com = _preve(predict, stats, [c for _, c in ps])
        delta = com - limpo
        j = PARAM_NAMES.index(param)
        resultado[pedal] = {
            "tipo": tipo,
            "parametro": param,
            "notas": len(ps),
            "fracao_subiu": float(np.mean(delta[:, j] > 0)),
            "mediana_delta": float(np.median(delta[:, j])),
            "mediana_limpo": float(np.median(limpo[:, j])),
            "mediana_pedal": float(np.median(com[:, j])),
            "mediana_delta_todos": {n: float(v) for n, v in zip(PARAM_NAMES, np.median(delta, axis=0))},
        }
    return resultado
