"""Gráfico do MAE por parâmetro: preset médio × CNN em test_in e test_out."""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = Path(sys.argv[1])
saida = Path(sys.argv[2])
cnn = json.loads((res / "cnn_mae.json").read_text(encoding="utf-8"))
nomes = list(cnn["test_in"]["modelo"])
media = [cnn["test_in"]["media"][n] for n in nomes]
cin = [cnn["test_in"]["modelo"][n] for n in nomes]
cout = [cnn["test_out"]["modelo"][n] for n in nomes]

# ordena do parâmetro mais bem estimado para o pior (ganho relativo à média em test_in)
ordem = np.argsort([c / m for c, m in zip(cin, media)])
nomes = [nomes[i] for i in ordem]
media, cin, cout = ([v[i] for i in ordem] for v in (media, cin, cout))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
y = np.arange(len(nomes))
h = 0.26
ax.barh(y - h, media, h, label="Preset médio", color="#B4B2A9")
ax.barh(y, cin, h, label="CNN, test_in", color="#378ADD")
ax.barh(y + h, cout, h, label="CNN, test_out", color="#0C447C")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
ax.set_yticks(y, nomes)
ax.invert_yaxis()
ax.set_xlabel("Erro médio absoluto (parâmetros normalizados de 0 a 1)")
ax.set_xlim(0, 0.32)
ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
ax.set_axisbelow(True)
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(saida)
print(saida, fig.get_size_inches())
