"""LatÃªncia de ida e volta pela WASAPI exclusiva (44,1 kHz, saÃ­da estÃ©reo), com o cabo de loopback."""
import sys

import numpy as np
import sounddevice as sd

sys.path.insert(0, ".")
from timbrepro.latency import estimate_delay, make_click

SR = 44100
ex = sd.WasapiSettings(exclusive=True)
for bloco in (256, 128):
    click = make_click(SR)
    est = np.column_stack([click, click]).astype(np.float32)
    atrasos = []
    try:
        for _ in range(10):
            rec = sd.playrec(est, samplerate=SR, channels=1, device=(20, 19), blocksize=bloco,
                             latency="low", extra_settings=(ex, ex), blocking=True)
            atrasos.append(estimate_delay(click, rec[:, 0], SR))
        print(f"exclusivo {SR} Hz bloco {bloco}: mÃ©dia {np.mean(atrasos):.1f} ms, pior {np.max(atrasos):.1f} ms")
    except Exception as e:
        print(f"exclusivo bloco {bloco}: falhou ({e})")
