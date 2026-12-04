"""Chaves do modelo com stems de separadores diferentes, nas 5 músicas e nas misturas de teste."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
from timbrepro.audio import read_mono
from timbrepro.match import pick_windows, predict_params
from timbrepro.model import load_predictor

modelo = load_predictor(sys.argv[1])
out = Path(sys.argv[2])
arquivos = sorted(Path("data/musicas").iterdir()) + sorted(Path(sys.argv[3]).glob("*_drive_acomp*.wav"))
separadores = {"htdemucs_6s": "guitar", "htdemucs_ft": "other", "htdemucs": "other"}
for nome, stem in separadores.items():
    for f in arquivos:
        alvo = out / nome / f.stem / f"{stem}.wav"
        if not alvo.exists():
            subprocess.run([sys.executable, "-m", "demucs", "-n", nome, "--two-stems", stem, "-d", "cuda",
                            "-o", str(out), str(f)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _, ch = predict_params(*modelo, pick_windows(read_mono(alvo)), detalhes=True)
        print(f"{nome:12s} {f.stem[:34]:34s} delay_on={ch['delay_on']:.2f} reverb_on={ch['reverb_on']:.2f}", flush=True)
