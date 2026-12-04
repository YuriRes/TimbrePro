"""Monta o painel de demonstração em data/resultados/painel/ a partir dos resultados já gerados.

Uso (da raiz do repositório): python scripts/painel/montar.py [data/resultados]

Precisa, em data/resultados/: cnn_mae.json, resnet_mae.json, 2_train_cnn.log, 3_train_resnet.log,
avaliacao_cnn.json, egfx_cnn.json, analise/ (de analise_testes.py) e musica/ (de teste_musicas.py).
Não precisa de GPU: só copia áudios, desenha gráficos e escreve o HTML.
"""
import shutil
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).parent
res = Path(sys.argv[1] if len(sys.argv) > 1 else "data/resultados")
painel = res / "painel"


def roda(script, *args):
    subprocess.run([sys.executable, str(AQUI / script), *map(str, args)], check=True)


def copia(origem, destino, padrao):
    destino.mkdir(parents=True, exist_ok=True)
    for arq in sorted(origem.glob(padrao)):
        shutil.copy(arq, destino / arq.name)


copia(res / "analise" / "audio", painel / "audio", "*.wav")
copia(res / "musica", painel / "audio" / "musica", "demo_*.wav")
# trechos das gravações originais: só na versão local (direitos autorais), nunca publicar
copia(res / "musica", painel / "audio" / "musica_local", "*_guitarra_janelas.wav")

(painel / "img").mkdir(parents=True, exist_ok=True)
roda("grafico_mae.py", res, painel / "img" / "grafico_mae.png")
roda("graficos_extras.py", res, painel / "img")  # grafico_dispersao.png e grafico_curvas.png
roda("espectrogramas.py", painel)
roda("gerar_html.py", res)
print(f"painel pronto: {painel / 'index.html'} (local) e {painel / 'artifact.html'} (para publicar)")
