"""Análises extras para os resultados parciais, rodadas no PC com o dataset e a GPU.

1. Previsões da CNN em test_in e test_out (para o gráfico real × previsto).
2. MAE ponderado separado por tipo de conteúdo (música/lick × exercício).
3. Exemplos de áudio do test_out: referência, preset previsto e preset médio, a partir do mesmo DI.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # a raiz do repositório, para achar timbrepro
import timbrepro  # noqa: E402,F401  (antes do numpy: limita as threads do BLAS)

import json

import numpy as np
import soundfile as sf

from timbrepro.dataset import MUSICAL, read_window, render_example
from timbrepro.evaluate import mel_l1
from timbrepro.model import load_predictor
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE
from timbrepro.prepare import read_manifest
from timbrepro.train import mae_ponderado

DADOS = Path("data/dataset")  # rode da raiz do repositório
SAIDA = Path("data/resultados/analise")
SAIDA.mkdir(parents=True, exist_ok=True)
(SAIDA / "audio").mkdir(exist_ok=True)

predict, stats = load_predictor("checkpoints/cnn.pt")
manifesto = {l["id"]: l for l in read_manifest("data/manifest.csv")}
media_treino = np.concatenate([np.load(p)["params"] for p in sorted((DADOS / "train").glob("shard_*.npz"))]).mean(axis=0)


def carrega(particao):
    shards = sorted((DADOS / particao).glob("shard_*.npz"))
    mels = np.concatenate([np.load(p)["mels"] for p in shards]).astype(np.float32)
    params = np.concatenate([np.load(p)["params"] for p in shards]).astype(np.float64)
    ids = np.concatenate([np.load(p)["clip_ids"] for p in shards]).astype(str)
    return mels, params, ids


resumo = {}
for particao in ("test_in", "test_out"):
    mels, reais, ids = carrega(particao)
    x = ((mels - stats["mean"]) / stats["std"])[:, None]
    prev = np.concatenate([predict(x[i:i + 256]) for i in range(0, len(x), 256)]).astype(np.float64)
    np.savez(SAIDA / f"prev_{particao}.npz", previsto=prev, real=reais, clip_ids=ids)

    conteudo = np.array([manifesto[i.rsplit("@", 1)[0]]["conteudo"] for i in ids])
    musical = np.isin(conteudo, MUSICAL)
    resumo[particao] = {}
    for nome, mascara in (("musical", musical), ("exercicio", ~musical), ("todos", np.ones_like(musical))):
        if mascara.sum() == 0:
            continue
        m = mae_ponderado(prev[mascara], reais[mascara])
        b = mae_ponderado(np.broadcast_to(media_treino, reais[mascara].shape), reais[mascara])
        resumo[particao][nome] = {"exemplos": int(mascara.sum()), "mae_modelo": float(m.mean()),
                                  "mae_media": float(b.mean()),
                                  "por_parametro": {n: float(v) for n, v in zip(PARAM_NAMES, m)}}

    if particao == "test_out":
        # 5 exemplos variados: os de maior drive, delay e reverb reais e 2 do meio
        escolhas = []
        for j in (PARAM_NAMES.index("drive_gain"), PARAM_NAMES.index("delay_mix"),
                  PARAM_NAMES.index("reverb_mix")):
            for k in np.argsort(-reais[:, j]):
                if k not in escolhas:
                    escolhas.append(int(k))
                    break
        escolhas += [k for k in (len(ids) // 3, 2 * len(ids) // 3) if k not in escolhas]
        exemplos = []
        di = {p.stem: p for p in Path("data/di").rglob("*.flac")}
        for n, k in enumerate(escolhas, 1):
            rid, inicio = ids[k].rsplit("@", 1)
            seco = read_window(di[rid], int(inicio))
            ref = render_example(seco, reais[k])
            versoes = {"1_referencia": ref, "2_cnn": render_example(seco, np.clip(prev[k], 0, 1)),
                       "3_preset_medio": render_example(seco, media_treino)}
            for nome, audio in versoes.items():
                sf.write(SAIDA / "audio" / f"exemplo{n}_{nome}.wav", audio, SAMPLE_RATE, subtype="PCM_24")
            sf.write(SAIDA / "audio" / f"exemplo{n}_0_di_limpo.wav", seco[-3 * SAMPLE_RATE:], SAMPLE_RATE,
                     subtype="PCM_24")
            exemplos.append({"exemplo": n, "origem": ids[k], "guitarra": manifesto[rid]["guitarra"],
                             "real": dict(zip(PARAM_NAMES, map(float, reais[k]))),
                             "cnn": dict(zip(PARAM_NAMES, map(float, np.clip(prev[k], 0, 1)))),
                             "mel_l1_cnn": mel_l1(ref, versoes["2_cnn"]),
                             "mel_l1_media": mel_l1(ref, versoes["3_preset_medio"])})
        (SAIDA / "audio" / "exemplos.json").write_text(json.dumps(exemplos, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")

(SAIDA / "por_conteudo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
for particao, r in resumo.items():
    for nome, v in r.items():
        print(f"{particao:<9} {nome:<10} {v['exemplos']:5d} ex  MAE modelo {v['mae_modelo']:.3f}  preset médio {v['mae_media']:.3f}")
