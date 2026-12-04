"""Uma imagem de espectrograma mel para cada exemplo de áudio do painel (img/<nome>.png).

Uso: python scripts/painel/espectrogramas.py data/resultados/painel
Todas as imagens usam a mesma escala de cor, para as versões de um exemplo serem comparáveis.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # a raiz do repositório, para achar timbrepro
import timbrepro  # noqa: E402,F401  (antes do numpy: limita as threads do BLAS)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from timbrepro.features import log_mel

painel = Path(sys.argv[1])
(painel / "img").mkdir(exist_ok=True)

mels = {}
for arq in sorted((painel / "audio").glob("exemplo*.wav")):
    audio, sr = sf.read(arq)
    audio = audio[:3 * sr]
    if len(audio) < 3 * sr:
        audio = np.pad(audio, (0, 3 * sr - len(audio)))
    mels[arq.stem] = log_mel(audio)

vmin = min(float(m.min()) for m in mels.values())
vmax = max(float(m.max()) for m in mels.values())
for nome, mel in mels.items():
    fig = plt.figure(figsize=(3.2, 1.5), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax.axis("off")
    fig.savefig(painel / "img" / f"{nome}.png")
    plt.close(fig)
print(len(mels), "espectrogramas")
