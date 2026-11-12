"""Leitura de áudio: mono, na taxa de amostragem do projeto."""

from scipy.signal import resample_poly

from timbrepro.params import SAMPLE_RATE


def read_mono(path):
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    audio = audio.mean(axis=1)
    return audio if sr == SAMPLE_RATE else resample_poly(audio, SAMPLE_RATE, sr)
