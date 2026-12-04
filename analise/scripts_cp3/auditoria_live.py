"""Auditoria da cadeia ao vivo: mede o que os testes só conferem por limiar.

python analise/scripts_cp3/auditoria_live.py [--sem-interface]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from timbrepro.audio import read_mono  # noqa: E402
from timbrepro.calibracao import ganho_salvo  # noqa: E402
from timbrepro.chain import FxChain  # noqa: E402
from timbrepro.onda import ltas  # noqa: E402
from timbrepro.params import PARAM_NAMES, load_preset  # noqa: E402
from timbrepro.prepare import normalize_level  # noqa: E402

PRESETS = sorted(Path("results/cp3/presets/cp3_delay_limitado").glob("*.json"))
DI = Path("data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac")


def antes_do_clip(chain, x):
    """O que a cadeia produz antes do np.clip final."""
    import timbrepro.chain as c
    original = c.np.clip
    c.np.clip = lambda v, lo, hi: v
    try:
        return chain.process(x)
    finally:
        c.np.clip = original


def aliasing_db(sr, gain, f0=2960.0, n=None):
    """Energia fora dos harmônicos de f0 relativa ao total, só o overdrive."""
    from timbrepro.effects import Overdrive
    n = n or sr
    t = np.arange(n) / sr
    x = 0.1 * np.sin(2 * np.pi * f0 * t)
    y = Overdrive(sr).process(x, gain, 1.0, 1.0)[sr // 10:]
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    harm = np.zeros_like(spec, dtype=bool)
    for k in range(1, int(sr / 2 / f0) + 1):
        harm |= np.abs(freqs - k * f0) < 15
    harm |= freqs < 15
    return 10 * np.log10(spec[~harm].sum() / spec.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem-interface", action="store_true")
    a = ap.parse_args()
    r = {}
    seco48, _ = normalize_level(read_mono(DI)[:20 * 48000])
    seco44 = resample_poly(seco48, 147, 160)
    g = 10 ** (ganho_salvo() / 20)
    r["ganho_entrada_db"] = ganho_salvo()

    # 1) clipping no fim da cadeia, com o DI no nível do treino
    clip = {}
    for p in PRESETS:
        y = antes_do_clip(FxChain(load_preset(p), 44100), seco44)
        clip[p.stem] = {"pico": round(float(np.abs(y).max()), 2),
                        "amostras_clipadas_pct": round(100 * float(np.mean(np.abs(y) > 1)), 2)}
    r["clip_fim_da_cadeia"] = clip

    # 2) aliasing do overdrive (sem sobreamostragem), nos ganhos dos presets
    r["aliasing_overdrive_db"] = {
        p.stem: round(aliasing_db(44100, float(load_preset(p)[PARAM_NAMES.index("drive_gain")])), 1)
        for p in PRESETS}

    # 3) 44,1 x 48 kHz: o mesmo preset deve soar igual
    dif = {}
    for p in PRESETS:
        y48 = FxChain(load_preset(p), 48000).process(seco48)
        y44 = resample_poly(FxChain(load_preset(p), 44100).process(seco44), 160, 147)
        dif[p.stem] = round(float(np.sqrt(np.mean((ltas(y48[:len(y44)]) - ltas(y44[:len(y48)])) ** 2))), 2)
    r["ltas_44_vs_48_db"] = dif

    # 4) estabilidade com tudo no máximo
    rng = np.random.default_rng(0)
    y = antes_do_clip(FxChain(np.ones(11), 44100), 0.3 * rng.uniform(-1, 1, 60 * 44100))
    r["estabilidade_tudo_no_max"] = {"finito": bool(np.isfinite(y).all()), "pico": round(float(np.abs(y).max()), 2),
                                     "rms_ultimo_s_db": round(float(10 * np.log10(np.mean(y[-44100:] ** 2))), 1)}

    # 5) nível da entrada real
    if not a.sem_interface:
        import os
        os.environ.setdefault("TIMBREPRO_WASAPI", "exclusivo")
        from timbrepro.verifica import mede_entrada
        rms_db, pico_db = mede_entrada(2.0)
        r["entrada_real"] = {"rms_dbfs": round(rms_db, 1), "pico_dbfs": round(pico_db, 1),
                             "rms_depois_do_ganho_dbfs": round(rms_db + ganho_salvo(), 1)}
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
