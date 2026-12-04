"""Tenta abrir a interface USB por WASAPI a 48 kHz com conversão automática ou em modo exclusivo."""
import sounddevice as sd

ENT, SAI = 20, 19
opcoes = {
    "auto_convert": sd.WasapiSettings(auto_convert=True),
    "exclusivo": sd.WasapiSettings(exclusive=True),
}
for nome, ajuste in opcoes.items():
    for sr in (48000, 44100):
        for bloco in (128, 256):
            try:
                with sd.Stream(device=(ENT, SAI), samplerate=sr, blocksize=bloco, channels=(1, 2),
                               dtype="float32", latency="low", extra_settings=(ajuste, ajuste),
                               callback=lambda i, o, f, t, s: o.fill(0)) as st:
                    sd.sleep(800)
                    print(f"{nome:12s} {sr} Hz bloco {bloco}: ok, entrada {st.latency[0]*1000:.1f} ms, saída {st.latency[1]*1000:.1f} ms")
            except Exception as e:
                print(f"{nome:12s} {sr} Hz bloco {bloco}: falhou ({e})")
