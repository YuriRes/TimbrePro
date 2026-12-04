"""Noise gate na entrada do live, antes do drive: atenua o chiado entre as notas.

O gate antigo decidia pelo RMS de cada bloco de 256 amostras, depois do ganho de entrada, com
limiar fixo e piso de −80 dB. Com o chiado da Blackbox (~−62 dBFS cru, −43 depois dos +18,8 dB
de ganho) ele ou ficava sempre aberto ou cortava o fim das notas, e a decisão por bloco fazia o
ganho pular de 5,8 em 5,8 ms. Este decide amostra a amostra:

- detecta pelo envelope de pico da entrada crua, antes do ganho, então o limiar não muda quando
  o ganho de entrada muda e pode vir direto do chiado medido (`verifica`);
- abre acima de `open_db` e só fecha abaixo de `close_db` (histerese), depois de `hold_s`;
- abre em `attack_s` (~1 ms) e fecha em `release_s` (~150 ms), atenuando até `range_db` em vez de
  zerar: o fim da nota some aos poucos, sem corte seco nem chattering.
"""

import numpy as np

from timbrepro.params import SAMPLE_RATE

ENVELOPE_RELEASE_S = 0.02  # queda do detector de pico; mais curto deixa o envelope "tremer"


class NoiseGate:
    def __init__(self, open_db=-48.0, close_db=None, attack_s=0.001, hold_s=0.05, release_s=0.15,
                 range_db=-30.0, sr=SAMPLE_RATE):
        self.open_db = float(open_db)
        self.close_db = float(open_db - 6.0 if close_db is None else close_db)
        if self.close_db > self.open_db:
            raise ValueError("close_db precisa ficar abaixo de open_db")
        self._open_lin = 10 ** (self.open_db / 20)
        self._close_lin = 10 ** (self.close_db / 20)
        self._attack = float(np.exp(-1 / (attack_s * sr)))
        self._release = float(np.exp(-1 / (release_s * sr)))
        self._env_decay = float(np.exp(-1 / (ENVELOPE_RELEASE_S * sr)))
        self._hold = int(hold_s * sr)
        self._floor = 10 ** (range_db / 20)
        self._gain = self._floor
        self._env = 0.0
        self._open = False
        self._hold_left = 0
        self.samples_open = 0
        self.samples = 0
        self.transitions = 0

    @property
    def blocks(self):  # compatível com o resumo do live
        return self.samples

    @property
    def blocks_closed(self):
        return self.samples - self.samples_open

    def process(self, x, detect=None):
        """Devolve `x` com o ganho do gate; decide pelo envelope de `detect` (a entrada crua)."""
        x = np.asarray(x, dtype=np.float64)
        d = np.abs(np.asarray(x if detect is None else detect, dtype=np.float64))
        gain = np.empty(len(x))
        env, g, aberto, hold = self._env, self._gain, self._open, self._hold_left
        env_decay, att, rel, piso = self._env_decay, self._attack, self._release, self._floor
        abre, fecha, hold_n = self._open_lin, self._close_lin, self._hold
        n_aberto = trocas = 0
        for i in range(len(x)):
            a = d[i]
            env = a if a > env else env * env_decay
            if env >= abre:
                if not aberto:
                    trocas += 1
                aberto, hold = True, hold_n
            elif env < fecha and aberto:
                if hold > 0:
                    hold -= 1
                else:
                    aberto = False
                    trocas += 1
            if aberto:
                g = 1.0 - (1.0 - g) * att
                n_aberto += 1
            else:
                g = piso + (g - piso) * rel
            gain[i] = g
        self._env, self._gain, self._open, self._hold_left = env, g, aberto, hold
        self.samples += len(x)
        self.samples_open += n_aberto
        self.transitions += trocas
        return x * gain


def limiares_do_chiado(envelope_db, margem_fecha_db=3.0, histerese_db=6.0):
    """(open_db, close_db) a partir do pico do envelope do chiado medido com a guitarra parada."""
    fecha = envelope_db + margem_fecha_db
    return fecha + histerese_db, fecha


def envelope_pico_db(x, sr=SAMPLE_RATE, percentil=99.5):
    """O mesmo detector do gate, num trecho de chiado: o nível que o envelope quase nunca passa."""
    decay = np.exp(-1 / (ENVELOPE_RELEASE_S * sr))
    env, out = 0.0, np.empty(len(x))
    for i, a in enumerate(np.abs(np.asarray(x, dtype=np.float64))):
        env = a if a > env else env * decay
        out[i] = env
    return float(20 * np.log10(np.percentile(out, percentil) + 1e-12))
