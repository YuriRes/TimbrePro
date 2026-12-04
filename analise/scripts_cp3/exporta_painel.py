"""Exporta os dados do painel para a versão estática (artefato): formas de onda, LTAS, parâmetros
e as prévias geradas pelo TimbrePro em MP3. As gravações originais e os stems não vão como áudio,
só como forma de onda e espectro."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, ".")
from timbrepro import painel

OUT = Path(sys.argv[1])
(OUT / "audio").mkdir(parents=True, exist_ok=True)


def mp3(origem, nome):
    x, sr = sf.read(origem, dtype="float32")
    sf.write(OUT / "audio" / f"{nome}.mp3", x, sr, format="MP3")
    return f"audio/{nome}.mp3"


def onda(caminho):
    o = painel._onda(caminho, pontos=600)
    return {"min": o["min"], "max": o["max"], "ltas": o["ltas"], "duracao": round(o["duracao"], 2)}


dados = {"conjuntos": painel.CONJUNTOS, "parametros": list(painel.PARAM_NAMES), "trecho_s": painel.TRECHO_S,
         "di": {**onda(painel._audio(None, "di")), "audio": mp3(painel._audio(None, "di"), "di_seco")},
         "musicas": []}
for m in painel.estado_musicas():
    nome = m["nome"]
    item = {"nome": nome, "inicio_s": painel._inicio_trecho(nome), "mix": onda(painel._audio(nome, "mix")),
            "guitarra": onda(painel._audio(nome, "guitarra")), "presets": {}}
    for c in painel.CONJUNTOS:
        cam = painel._audio(nome, "preset", c)
        item["presets"][c] = {"params": m["presets"][c]["params"], **onda(cam), "audio": mp3(cam, f"{nome}__{c}")}
    dados["musicas"].append(item)
    print(nome, "ok")
(OUT / "dados.json").write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
(OUT / "index.html").write_text(painel.PAGINA_COMPLETA.read_text(encoding="utf-8"), encoding="utf-8")
print("dados.json", (OUT / "dados.json").stat().st_size // 1024, "KB")
