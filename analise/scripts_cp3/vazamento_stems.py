"""Chaves do modelo nos stems já separados do teste de vazamento (guitarra sem delay + acompanhamento)."""
import sys
from pathlib import Path

sys.path.insert(0, ".")
from timbrepro.audio import read_mono
from timbrepro.match import pick_windows, predict_params
from timbrepro.model import load_predictor

for ck in sys.argv[2:]:
    modelo = load_predictor(ck)
    for stem in sorted(Path(sys.argv[1]).glob("*acomp*/guitar.wav")) + sorted(Path(sys.argv[1]).glob("teste_*/guitar.wav")):
        _, ch = predict_params(*modelo, pick_windows(read_mono(stem)), detalhes=True)
        print(f"{Path(ck).parent.name:6s} {stem.parent.name[:34]:34s} delay_on={ch['delay_on']:.2f} reverb_on={ch['reverb_on']:.2f}")
