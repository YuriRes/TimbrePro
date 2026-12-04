"""`live.run` de ponta a ponta com um sounddevice falso: nenhum som sai, mas o caminho é o do painel."""

import builtins
import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

from timbrepro import live

PRESET = sorted(Path(__file__).parent.parent.glob("presets/*.json"))[0]
SR = 44100


class _Par(list):
    """Como o _InputOutputPair do sounddevice: indexa, mas não itera."""
    __iter__ = None


def _sd_falso(blocos):
    sd = types.ModuleType("sounddevice")

    class WasapiSettings:
        def __init__(self, exclusive=False, auto_convert=False):
            self.exclusive = exclusive

    class Stream:
        latency = (0.01, 0.01)

        def __init__(self, callback, device, **_):
            self.callback, sd.aberto_com = callback, device

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    w = WasapiSettings(exclusive=True)
    sd.WasapiSettings, sd.Stream = WasapiSettings, Stream
    sd.default = types.SimpleNamespace(extra_settings=_Par([w, w]))
    sd.query_hostapis = lambda: [{"name": "MME"}, {"name": "Windows WASAPI"}]
    sd.query_devices = lambda: [
        {"name": "Microfone (USB-Audio)", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Alto-falantes (USB-Audio)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Microfone (USB-Audio)", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0},
    ]
    return sd


def test_tocar_junto_pelo_caminho_do_painel(tmp_path, monkeypatch):
    sd = _sd_falso(0)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(live, "CACHE_NIVEIS", tmp_path / "niveis.json")
    trecho = tmp_path / "trecho.wav"
    sf.write(trecho, 0.1 * np.sin(np.arange(SR // 2) / 10), SR)
    pasta = tmp_path / "grav"
    pasta.mkdir()
    (pasta / "pedido.json").write_text(json.dumps({"musica": "x", "fonte": "acomp"}))

    streams = []
    original = sd.Stream.__init__

    def guarda(self, callback, device, **kw):
        original(self, callback, device, **kw)
        streams.append(self)
    monkeypatch.setattr(sd.Stream, "__init__", guarda)

    def entrada(_prompt=""):
        cb, n = streams[0].callback, 256
        for _ in range(int(3 * SR / n)):  # 2 s de contagem + 0,5 s de trecho + folga
            ind = np.full((n, 1), 0.01, dtype=np.float32)
            out = np.zeros((n, 2), dtype=np.float32)
            cb(ind, out, n, None, None)
        return ""
    monkeypatch.setattr(builtins, "input", entrada)

    live.run(PRESET, 256, device="USB-Audio", sr=SR, grava=str(pasta), junto=str(trecho), latencia_ms=38.5)

    assert sd.aberto_com == (2, 1)  # entrada e saída WASAPI, achadas pelo nome
    for nome in ("entrada.wav", "saida.wav", "mix.wav", "info.json"):
        assert (pasta / nome).exists(), nome
    x, sr = sf.read(pasta / "saida.wav")
    assert sr == SR and len(x) == SR // 2
    assert json.loads((pasta / "info.json").read_text())["musica"] == "x"
