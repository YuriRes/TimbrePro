"""Tocar junto: contagem, trecho da música no fone e gravação alinhada com ele.

O callback do live chama `TocarJunto.bloco` a cada bloco. A trilha (cliques da contagem e depois o
trecho) sai misturada ao som da guitarra. A guitarra que o músico toca junto com a amostra k da
trilha chega à entrada `latencia` amostras depois (ida pela saída, volta pela entrada), então a
gravação alinhada é o que entrou entre C + latência e C + latência + N, com C a contagem e N o trecho.
"""

import json
import threading
from pathlib import Path

import numpy as np


def cliques(sr, batidas=4, bpm=120):
    """Contagem: `batidas` bipes de 30 ms, o primeiro mais agudo."""
    batida = int(round(60 / bpm * sr))
    t = np.arange(int(0.03 * sr)) / sr
    env = np.exp(-t / 0.008)
    trilha = np.zeros(batida * batidas)
    for b in range(batidas):
        f = 1500 if b == 0 else 1000
        trilha[b * batida:b * batida + len(t)] = 0.5 * np.sin(2 * np.pi * f * t) * env
    return trilha


class TocarJunto:
    def __init__(self, acomp, sr, pasta, latencia_ms, acomp_db=-6.0, batidas=4, bpm=120, info=None):
        self.sr = sr
        self.contagem = cliques(sr, batidas, bpm)
        self.acomp = np.asarray(acomp, dtype=np.float64)
        self.ganho = 10 ** (acomp_db / 20)
        self.trilha = np.concatenate([self.contagem, self.acomp * self.ganho])
        self.latencia = int(round(latencia_ms / 1000 * sr))
        self.fim = len(self.contagem) + self.latencia + len(self.acomp)
        self.pasta = Path(pasta)
        self.info = dict(info or {}, latencia_ms=latencia_ms, acomp_db=acomp_db, sr=sr)
        self._in, self._out = [], []
        self.pos = 0
        self.pronto = threading.Event()
        self.salvo = None

    @property
    def tocando(self):
        return self.pos < len(self.trilha)

    def bloco(self, x, y):
        """Guarda a entrada crua `x` e a saída processada `y`; devolve a trilha deste bloco."""
        n = len(x)
        if self.pos < self.fim:
            self._in.append(np.array(x, dtype=np.float64))
            self._out.append(np.array(y, dtype=np.float64))
        trecho = self.trilha[self.pos:self.pos + n]
        self.pos += n
        if self.pos >= self.fim and not self.pronto.is_set():
            self.pronto.set()
        return np.pad(trecho, (0, n - len(trecho)))

    def alinhado(self):
        """(entrada, saída) recortadas e alinhadas com o trecho, do mesmo tamanho dele."""
        ini, n = len(self.contagem) + self.latencia, len(self.acomp)
        x, y = np.concatenate(self._in), np.concatenate(self._out)
        corta = lambda v: np.pad(v[ini:ini + n], (0, max(0, n - len(v[ini:ini + n]))))
        return corta(x), corta(y)

    def salvar(self):
        import soundfile as sf

        x, y = self.alinhado()
        self.pasta.mkdir(parents=True, exist_ok=True)
        sf.write(self.pasta / "entrada.wav", x.astype(np.float32), self.sr, subtype="FLOAT")
        sf.write(self.pasta / "saida.wav", y.astype(np.float32), self.sr, subtype="FLOAT")
        sf.write(self.pasta / "acompanhamento.wav", self.acomp.astype(np.float32), self.sr, subtype="FLOAT")
        mix = y + self.acomp * self.ganho
        mix = mix * min(1.0, 0.95 / max(np.abs(mix).max(), 1e-9))
        sf.write(self.pasta / "mix.wav", mix.astype(np.float32), self.sr, subtype="FLOAT")
        (self.pasta / "info.json").write_text(json.dumps(self.info, ensure_ascii=False, indent=2), encoding="utf-8")
        self.salvo = self.pasta
        return self.pasta

    def salvar_quando_pronto(self, aviso=print):
        """Grava os arquivos numa thread assim que o trecho termina, sem parar o live."""

        def espera():
            self.pronto.wait()
            pasta = self.salvar()
            aviso(f"gravação alinhada salva em {pasta}: entrada.wav, saida.wav, mix.wav")

        threading.Thread(target=espera, daemon=True).start()


def carrega_trecho(caminho, sr):
    """Lê o trecho (wav da cache do painel) na taxa do stream."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr_arq = sf.read(caminho, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr_arq != sr:
        from math import gcd
        g = gcd(int(sr), int(sr_arq))
        x = resample_poly(x, int(sr) // g, int(sr_arq) // g)
    return x
