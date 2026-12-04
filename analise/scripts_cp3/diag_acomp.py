"""O acompanhamento sintético + Demucs reproduz o falso delay_on das músicas reais?"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, ".")
from timbrepro.acomp import mistura
from timbrepro.audio import read_mono
from timbrepro.chain import FxChain
from timbrepro.match import pick_windows, predict_params, separate_guitar
from timbrepro.model import load_predictor
from timbrepro.params import SAMPLE_RATE as SR
from timbrepro.prepare import normalize_level

modelo = load_predictor(sys.argv[1])
work = Path(sys.argv[2]); work.mkdir(parents=True, exist_ok=True)


def p(nome, audio):
    _, ch = predict_params(*modelo, pick_windows(audio), detalhes=True)
    print(f"{nome:44s} delay_on={ch['delay_on']:.2f} reverb_on={ch['reverb_on']:.2f}", flush=True)


def caixa(x):
    x = sosfilt(butter(2, 90, "highpass", fs=SR, output="sos"), x)
    return sosfilt(butter(8, 4500, "lowpass", fs=SR, output="sos"), x)


drive = np.array([.9, .5, .5, .5, .5, .5, .5, .3, 0, .5, 0.])
limpo = np.array([.1, .6, .5, .5, .5, .5, .5, .3, 0, .5, 0.])
for di in ("data/di/idmt/idmt_d4_careersg_slow_rock_6_100BPM.flac",
           "data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac"):
    seco, _ = normalize_level(read_mono(di)[:40 * SR])
    for nome_p, preset in (("drive", drive), ("limpo", limpo)):
        gtr = caixa(FxChain(preset).process(seco))
        base = f"{Path(di).stem[-12:]}_{nome_p}"
        p(f"{base} sem mistura", gtr)
        for seed in (1, 2):
            mix = mistura(gtr, np.random.default_rng(seed))
            f = work / f"{base}_acomp{seed}.wav"
            sf.write(f, mix / np.abs(mix).max() * 0.9, SR)
            p(f"  {base} + acomp sintético {seed} → Demucs", separate_guitar(f, work))
