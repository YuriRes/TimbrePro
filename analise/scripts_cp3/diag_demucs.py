"""Diagnóstico: o Demucs sozinho liga as chaves? Guitarra seca (sem delay/reverb) misturada com o
acompanhamento de uma música, separada de novo pelo Demucs. Só diagnóstico, nada vai para o treino."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, ".")
sys.path.insert(0, str(Path(__file__).parent))
from diag_chaves import caixa, comp, p, FxChain, normalize_level, read_mono, SR, modelo  # noqa
from timbrepro.match import separate_guitar

work = Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
drive = np.array([.9, .5, .5, .5, .5, .5, .5, .3, 0, .5, 0.])
di = "data/di/idmt/idmt_d4_careersg_slow_rock_6_100BPM.flac"
seco, _ = normalize_level(read_mono(di)[:40 * SR])
gtr = comp(caixa(FxChain(drive).process(seco)))
gtr = 0.3 * gtr / np.sqrt(np.mean(gtr ** 2)) * 0.25
p("guitarra sintética sem delay/reverb", gtr)
for musica in ("back_in_black", "paranoid"):
    acomp = read_mono(f"data/separado/htdemucs_6s/{musica}/no_guitar.wav")
    acomp = acomp[len(acomp) // 4:][:len(gtr)]
    for nome, mix in (("sozinha", gtr), (f"+ {musica}", gtr + acomp * np.sqrt(np.mean(gtr ** 2) / np.mean(acomp ** 2)))):
        f = work / f"teste_{nome.replace('+ ', 'com_')}.wav"
        sf.write(f, mix / np.abs(mix).max() * 0.9, SR)
        p(f"  Demucs({nome})", separate_guitar(f, work))
