"""Abre um stream mudo de 1 s em cada par entrada/saída da interface USB e mostra a latência informada."""
import sounddevice as sd

PARES = {"WDM-KS": (38, 37), "WASAPI": (20, 19), "DirectSound": (9, 15), "MME": (1, 7)}
for nome, (ent, sai) in PARES.items():
    for bloco in (128, 256):
        try:
            with sd.Stream(device=(ent, sai), samplerate=48000, blocksize=bloco, channels=(1, 2),
                           dtype="float32", latency="low", callback=lambda i, o, f, t, s: o.fill(0)) as st:
                sd.sleep(1000)
                print(f"{nome:12s} bloco {bloco}: ok, latência informada entrada {st.latency[0]*1000:.1f} ms, saída {st.latency[1]*1000:.1f} ms")
        except Exception as e:
            print(f"{nome:12s} bloco {bloco}: falhou ({e})")
