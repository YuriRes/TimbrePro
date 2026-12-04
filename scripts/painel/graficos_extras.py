"""Dispersão real × previsto (test_in) e curvas de perda de validação."""
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res, saida = Path(sys.argv[1]), Path(sys.argv[2])
NOMES = ["drive_gain", "drive_tone", "drive_level", "eq_low", "eq_mid", "eq_high", "delay_time",
         "delay_feedback", "delay_mix", "reverb_size", "reverb_mix"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
virgula = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))

# ---- dispersão ----
d = np.load(res / "analise" / "prev_test_in.npz")
prev, real = d["previsto"], d["real"]
escolhidos = ["reverb_mix", "drive_gain", "eq_high", "drive_level"]
fig, axes = plt.subplots(1, 4, figsize=(9, 2.6), dpi=200)
for ax, nome in zip(axes, escolhidos):
    j = NOMES.index(nome)
    mascara = np.ones(len(real), bool)
    if nome == "reverb_size":
        mascara = real[:, NOMES.index("reverb_mix")] > 0
    ax.scatter(real[mascara, j], prev[mascara, j], s=2, alpha=0.25, color="#185FA5", linewidths=0)
    ax.plot([0, 1], [0, 1], color="#888780", linewidth=0.8)
    r = np.corrcoef(real[mascara, j], prev[mascara, j])[0, 1]
    ax.set_title(f"{nome}  (r = {r:.2f})".replace(".", ","), fontsize=9)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
    marcas = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(marcas), ax.set_yticks(marcas)
    ax.xaxis.set_major_formatter(virgula), ax.yaxis.set_major_formatter(virgula)
    ax.set_xlabel("valor real")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
axes[0].set_ylabel("valor previsto")
fig.tight_layout()
fig.savefig(saida / "grafico_dispersao.png")

# ---- curvas ----
fig, ax = plt.subplots(figsize=(6.5, 2.8), dpi=200)
for arq, nome, cor in (("2_train_cnn.log", "CNN de 5 blocos", "#378ADD"),
                       ("3_train_resnet.log", "ResNet-18", "#0C447C")):
    texto = (res / arq).read_text(encoding="utf-8", errors="replace")
    perdas = [float(v) for v in re.findall(r"valida\S*o ([0-9.]+)", texto)]
    ax.plot(range(1, len(perdas) + 1), perdas, marker="o", markersize=2.5, linewidth=1.2, label=nome, color=cor)
ax.set_xlabel("época")
ax.set_ylabel("perda de validação (MSE ponderado)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
ax.grid(color="#DDDDDD", linewidth=0.6)
ax.set_axisbelow(True)
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(saida / "grafico_curvas.png")
print("ok", len(perdas))
