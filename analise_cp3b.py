"""Compara variantes do CP3 numa tabela só: erro, chaves, EGFxSet (direção e onda) e músicas.

Uso: python analise_cp3b.py nome=checkpoint[:mae.json] ... (as músicas só entram como avaliação).
Grava results/cp3_comparacao.json e imprime a tabela.
"""

import json
import sys
from pathlib import Path

import numpy as np

from timbrepro.audio import read_mono
from timbrepro.cp3 import musicas, preset_medio
from timbrepro.match import pick_windows, predict_params, separate_guitar
from timbrepro.model import load_predictor
from timbrepro.onda import avalia_egfx, avalia_musicas
from timbrepro.validate_real import valida

COMPARAVEIS = ("drive_gain", "drive_tone", "eq_low", "eq_mid", "eq_high", "delay_time",
               "delay_feedback", "reverb_size")
DIS = ["data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac",
       "data/di/idmt/idmt_d4_careersg_slow_rock_6_100BPM.flac",
       "data/di/guitar-techs/gt_P3_music_01.flac"]


def main():
    modelos, maes = {}, {}
    saida = Path("results/cp3_comparacao.json")
    for arg in sys.argv[1:]:
        if arg.startswith("--out="):
            saida = Path(arg[6:])
            continue
        nome, resto = arg.split("=", 1)
        ck, _, mae = resto.partition(";")
        modelos[nome] = load_predictor(ck)
        maes[nome] = mae
    r = {n: {} for n in modelos}
    for n, mae in maes.items():
        if mae and Path(mae).exists():
            m = json.loads(Path(mae).read_text(encoding="utf-8"))
            for part, v in m.items():
                d = v["modelo"]
                r[n][f"mae8_{part}"] = float(np.mean([d[k] for k in COMPARAVEIS]))
                for c in ("delay_on", "reverb_on"):
                    if c in d:
                        r[n][f"acc_{c}_{part}"] = 1 - d[c]
    for n, (p, s) in modelos.items():
        v = valida(p, s, Path("data/egfxset"))
        r[n]["egfx_direcao"] = {pedal: x["fracao_subiu"] for pedal, x in v.items()}
    extras = {"medio": preset_medio("data/dataset_cp3")}
    onda = avalia_egfx(modelos, "data/egfxset", extras, 100, 10)
    for n in list(modelos) + ["seco", "medio"]:
        r.setdefault(n, {})["egfx_onda"] = float(np.mean([onda[p][n]["mrstft_db"] for p in onda]))
        r[n]["egfx_onda_por_tipo"] = {
            t: float(np.mean([onda[p][n]["mrstft_db"] for p in ps]))
            for t, ps in {"distorcao": ["BluesDriver", "TubeScreamer", "RAT"],
                          "delay": ["Digital Delay", "TapeEcho", "Sweep Echo"],
                          "reverb": ["Plate Reverb", "Hall Reverb", "Spring Reverb"]}.items()}
    mus = avalia_musicas(modelos, "data/musicas", DIS, extras, 5)
    for n in list(modelos) + ["seco", "medio"]:
        r[n]["musicas_ltas"] = float(np.mean([mus[m][n]["ltas_db"] for m in mus]))
        if "ltas_matcheq_db" in next(iter(mus.values()))[n]:
            r[n]["musicas_ltas_matcheq"] = float(np.mean([mus[m][n]["ltas_matcheq_db"] for m in mus]))
    for caminho in musicas("data/musicas"):
        janelas = pick_windows(separate_guitar(caminho, Path("data/separado")))
        for n, (p, s) in modelos.items():
            _, ch = predict_params(p, s, janelas, detalhes=True)
            if ch:
                r[n].setdefault("chaves_musicas", {})[caminho.stem] = {k: round(v, 3) for k, v in ch.items()}
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(r, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
