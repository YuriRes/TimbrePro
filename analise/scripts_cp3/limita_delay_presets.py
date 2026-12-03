"""Gera results/cp3/presets/cp3_delay_limitado/ a partir dos presets do CP3 (pós-processamento)."""
import sys
from pathlib import Path

sys.path.insert(0, ".")
from timbrepro.match import write_preset
from timbrepro.params import load_preset
from timbrepro.saidas import limita_delay

ORIGEM, DESTINO = Path("results/cp3/presets/cp3"), Path("results/cp3/presets/cp3_delay_limitado")
for arquivo in sorted(ORIGEM.glob("*.json")):
    novo = limita_delay(load_preset(arquivo))
    write_preset(novo, DESTINO / arquivo.name, name=f"{arquivo.stem} (cp3, delay limitado)")
    print(arquivo.stem, "mix", round(novo[8], 3), "feedback", round(novo[7], 3))
