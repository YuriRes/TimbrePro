"""Noise gate na entrada do live, antes do drive: corta o chiado entre as notas."""

import numpy as np

from timbrepro.params import SAMPLE_RATE


class NoiseGate:
    """Abre quando o RMS do bloco passa de `threshold_db` e fecha abaixo dele menos a histerese.

    O ganho anda por uma exponencial a cada amostra (abre em ~1 ms, fecha em ~60 ms), para a
    nota não começar com clique nem ser cortada seca. `hold_s` segura o gate aberto no fim da nota.
    """

    def __init__(self, threshold_db=-50.0, hysteresis_db=6.0, attack_s=0.001, release_s=0.06,
                 hold_s=0.08, floor_db=-80.0, sr=SAMPLE_RATE):
        self.threshold_db = threshold_db
        self.hysteresis_db = hysteresis_db
        self._attack = np.exp(-1 / (attack_s * sr))
        self._release = np.exp(-1 / (release_s * sr))
        self._hold = int(hold_s * sr)
        self._floor = 10 ** (floor_db / 20)
        self._gain = self._floor
        self._open = False
        self._since_loud = self._hold
        self.blocks_closed = 0
        self.blocks = 0

    def process(self, x):
        n = len(x)
        level_db = 10 * np.log10(np.mean(x ** 2) + 1e-20)
        if level_db >= self.threshold_db:
            self._open, self._since_loud = True, 0
        else:
            self._since_loud += n
            if level_db < self.threshold_db - self.hysteresis_db and self._since_loud >= self._hold:
                self._open = False
        target = 1.0 if self._open else self._floor
        coef = self._attack if target > self._gain else self._release
        gain = target + (self._gain - target) * coef ** np.arange(1, n + 1)
        self._gain = gain[-1]
        self.blocks += 1
        self.blocks_closed += not self._open
        return x * gain
