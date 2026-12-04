"""Teste com música real: Demucs → 8 janelas → CNN e ResNet → preset; demonstrações sonoras.

Uso (da raiz do repositório): python scripts/painel/teste_musicas.py data/musicas/a.mp3 data/musicas/b.wav
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # a raiz do repositório, para achar timbrepro
import timbrepro  # noqa: E402,F401  (antes do numpy: limita as threads do BLAS)

import json

import numpy as np
import soundfile as sf

from timbrepro.dataset import CLIP_S, PREROLL_S, clip_starts, render_example
from timbrepro.match import pick_windows, predict_params, separate_guitar
from timbrepro.model import load_predictor
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE
from timbrepro.audio import read_mono

SAIDA = Path("data/resultados/musica")
SAIDA.mkdir(parents=True, exist_ok=True)
modelos = {nome: load_predictor(f"checkpoints/{nome}.pt") for nome in ("cnn", "resnet")}

# DI limpo para as demonstrações: Guitar-TECHS P3 (Sire T7, CC BY 4.0), ausente do treino
di = read_mono("data/di/guitar-techs/gt_P3_music_01.flac")
ini = clip_starts(di)[1]
seco = di[ini:ini + (PREROLL_S + 2 * CLIP_S) * SAMPLE_RATE]  # 1 s de pré-rolagem + 6 s
media = np.concatenate([np.load(p)["params"] for p in sorted(Path("data/dataset/train").glob("shard_*.npz"))]).mean(axis=0)


def renderiza(params):
    from timbrepro.chain import FxChain
    from timbrepro.dataset import normalize_peak

    return normalize_peak(FxChain(np.clip(params, 0, 1), SAMPLE_RATE).process(seco)[PREROLL_S * SAMPLE_RATE:])


sf.write(SAIDA / "demo_di_limpo.wav", seco[PREROLL_S * SAMPLE_RATE:], SAMPLE_RATE, subtype="PCM_24")
sf.write(SAIDA / "demo_preset_medio.wav", renderiza(media), SAMPLE_RATE, subtype="PCM_24")

resultado = {}
for arq in sys.argv[1:]:
    arq = Path(arq)
    guitarra = separate_guitar(arq, Path("data/separado"))
    janelas = pick_windows(guitarra)
    # posições das janelas escolhidas (para ouvir e conferir)
    tam = CLIP_S * SAMPLE_RATE
    rms = [np.sqrt(np.mean(guitarra[i:i + tam] ** 2)) for i in range(0, len(guitarra) - tam + 1, tam)]
    escolhidas = sorted(np.argsort(rms)[::-1][:8])
    sf.write(SAIDA / f"{arq.stem}_guitarra_janelas.wav", np.concatenate(janelas), SAMPLE_RATE, subtype="PCM_24")
    r = {"janelas_s": [int(i) * CLIP_S for i in escolhidas]}
    for nome, (predict, stats) in modelos.items():
        from timbrepro.dataset import normalize_peak
        from timbrepro.features import log_mel

        mels = np.stack([log_mel(normalize_peak(w)) for w in janelas])[:, None].astype(np.float32)
        por_janela = predict(((mels - stats["mean"]) / stats["std"]).astype(np.float32))
        preset = predict_params(predict, stats, janelas)
        r[nome] = {"preset": dict(zip(PARAM_NAMES, map(float, preset))),
                   "por_janela": [dict(zip(PARAM_NAMES, map(float, p))) for p in por_janela]}
        if nome == "cnn":
            sf.write(SAIDA / f"demo_preset_{arq.stem}.wav", renderiza(preset), SAMPLE_RATE, subtype="PCM_24")
    resultado[arq.stem] = r
    print(arq.stem, {k: round(v, 2) for k, v in r["cnn"]["preset"].items()}, flush=True)

(SAIDA / "resultado.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
print("ok")
