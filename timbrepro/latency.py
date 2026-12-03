"""Medição de latência de ida e volta: toca um clique e o grava de volta por um cabo de loopback."""

import numpy as np
from scipy.signal import chirp, correlate

from timbrepro.params import SAMPLE_RATE

LEAD_S = 0.5  # silêncio antes do clique
CHIRP_S = 0.01
TAIL_S = 1.0  # silêncio depois, para dar tempo de o sinal voltar
DETECTION_RATIO = 10  # pico da correlação mínimo, em múltiplos da mediana


def make_click(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Silêncio, chirp de 10 ms (1 a 10 kHz) e silêncio."""
    t = np.arange(int(CHIRP_S * sr)) / sr
    pulse = chirp(t, f0=1_000, f1=10_000, t1=CHIRP_S)
    return np.concatenate([np.zeros(int(LEAD_S * sr)), pulse, np.zeros(int(TAIL_S * sr))])


def estimate_delay(sent: np.ndarray, received: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Atraso em ms de `received` em relação a `sent` (positivo se chegou depois)."""
    corr = correlate(received, sent, mode="full", method="fft")
    peak = np.argmax(np.abs(corr))
    if not np.abs(corr[peak]) > DETECTION_RATIO * np.median(np.abs(corr)):
        raise ValueError("nenhum clique detectado")
    lag = peak - (len(sent) - 1)
    return lag / sr * 1000


def measure(device, block_size: int, repeats: int = 5, sr: int = SAMPLE_RATE) -> list[float]:
    """Toca o clique `repeats` vezes e devolve os atrasos medidos, em ms."""
    import sounddevice as sd

    click = make_click(sr)
    delays = []
    for _ in range(repeats):
        recorded = sd.playrec(click, samplerate=sr, channels=1, device=device,
                              blocksize=block_size, latency="low", blocking=True)
        delays.append(estimate_delay(click, recorded[:, 0], sr))
    return delays
