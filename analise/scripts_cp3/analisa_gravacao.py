"""Separa as causas do ruído do live a partir de uma gravação feita com `live --grava PASTA`.

Uso: python analise/scripts_cp3/analisa_gravacao.py PASTA PRESET GANHO_DB [BLOCO] [GATE_DB|sem]

1. Entrada crua: nível do ruído de fundo, picos e clipping na interface.
2. Saída: NaN, amostras presas em ±1 (o corte da cadeia) e saltos na fronteira dos blocos.
3. Renderiza a entrada crua offline pela mesma cadeia e compara com a saída do live. Se forem
   iguais, o live calculou certo, e o ruído que se ouve a mais vem depois (driver ou saída).
   A versão offline fica em offline.wav, para ouvir num player comum.
"""
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, ".")
from timbrepro.chain import FxChain
from timbrepro.gate import NoiseGate
from timbrepro.params import load_preset

pasta, preset, ganho_db = sys.argv[1], sys.argv[2], float(sys.argv[3])
bloco = int(sys.argv[4]) if len(sys.argv) > 4 else 256
gate_db = None if len(sys.argv) > 5 and sys.argv[5] == "sem" else float(sys.argv[5]) if len(sys.argv) > 5 else -50.0
x, sr = sf.read(f"{pasta}/entrada.wav")
y, _ = sf.read(f"{pasta}/saida.wav")
db = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-20)

rms_blocos = np.array([db(x[i:i + bloco]) for i in range(0, len(x) - bloco, bloco)])
print(f"[entrada] {len(x) / sr:.1f} s, pico {20 * np.log10(np.abs(x).max() + 1e-20):.1f} dBFS, "
      f"ruído de fundo (10% mais baixos) {np.percentile(rms_blocos, 10):.1f} dBFS, "
      f"amostras >= 0,99: {(np.abs(x) >= 0.99).sum()}")
print(f"           depois do ganho de {ganho_db:+.1f} dB, o ruído fica em "
      f"{np.percentile(rms_blocos, 10) + ganho_db:.1f} dBFS")

print(f"[saída]   NaN: {np.isnan(y).sum()}, amostras em ±1 (corte): {(np.abs(y) >= 0.999).sum()} "
      f"({100 * np.mean(np.abs(y) >= 0.999):.2f}%)")
salto = np.abs(np.diff(y))
fronteira = salto[bloco - 1::bloco]
print(f"           salto entre amostras: mediana dentro do bloco {np.median(salto):.4f}, "
      f"na fronteira {np.median(fronteira):.4f}; maior na fronteira {fronteira.max():.3f}, "
      f"maior no geral {salto.max():.3f}")

chain = FxChain(load_preset(preset), sr)
gate = NoiseGate(gate_db, sr=sr) if gate_db is not None else None
g = 10 ** (ganho_db / 20)
partes = []
for i in range(0, len(x), bloco):
    v = x[i:i + bloco] * g
    partes.append(chain.process(gate.process(v) if gate else v))
z = np.concatenate(partes)
sf.write(f"{pasta}/offline.wav", z.astype(np.float32), sr, subtype="FLOAT")
dif = db(z - y) - db(y)
print(f"[offline] diferença entre o live e a mesma cadeia offline: {dif:.1f} dB em relação ao sinal "
      f"({'iguais: o cálculo do live está certo' if dif < -60 else 'DIFERENTES: o live calculou outra coisa'})")
