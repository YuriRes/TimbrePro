"""Diagnóstico: o que faz as chaves delay_on/reverb_on ligarem em música real?"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, ".")
from timbrepro.audio import read_mono
from timbrepro.chain import FxChain
from timbrepro.match import pick_windows, predict_params
from timbrepro.model import load_predictor
from timbrepro.params import SAMPLE_RATE as SR
from timbrepro.prepare import normalize_level

modelo = load_predictor(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/cp3/cnn.pt")
DIS = ["data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac",
       "data/di/idmt/idmt_d4_careersg_slow_rock_6_100BPM.flac",
       "data/di/guitar-techs/gt_P3_music_01.flac"]


def caixa(x):
    """Caixa 4x12 grosseira: passa-altas 90 Hz, passa-baixas íngreme 4,5 kHz, pico em 2 kHz."""
    x = sosfilt(butter(2, 90, "highpass", fs=SR, output="sos"), x)
    x = sosfilt(butter(8, 4500, "lowpass", fs=SR, output="sos"), x)
    pico = sosfilt(butter(2, [1500, 2800], "bandpass", fs=SR, output="sos"), x)
    return x + 0.8 * pico


def comp(x, limiar=0.1, razao=8):
    """Compressor de pico simples (sustain de mixagem)."""
    env = np.abs(x)
    env = sosfilt(butter(1, 20, "lowpass", fs=SR, output="sos"), env)
    g = np.where(env > limiar, (limiar + (env - limiar) / razao) / np.maximum(env, 1e-9), 1.0)
    return x * g


def p(nome, audio):
    _, chaves = predict_params(*modelo, pick_windows(audio), detalhes=True)
    print(f"{nome:38s} delay_on={chaves.get('delay_on', float('nan')):.2f} reverb_on={chaves.get('reverb_on', float('nan')):.2f}")


neutro = np.array([0, .5, .5, .5, .5, .5, .5, .3, 0, .5, 0.])
drive = np.array([.9, .5, .5, .5, .5, .5, .5, .3, 0, .5, 0.])
for d in DIS:
    seco, _ = normalize_level(read_mono(d)[:30 * SR])
    print(Path(d).stem)
    p("  DI seco", seco)
    p("  DI cadeia neutra", FxChain(neutro).process(seco))
    p("  DI cadeia drive alto", FxChain(drive).process(seco))
    p("  DI + caixa", caixa(seco))
    p("  DI drive alto + caixa", caixa(FxChain(drive).process(seco)))
    p("  DI drive alto + caixa + comp", comp(caixa(FxChain(drive).process(seco))))
print("stems reais")
for s in sorted(Path("data/separado/htdemucs_6s").glob("*/guitar.wav")):
    p("  " + s.parent.name, read_mono(s))
