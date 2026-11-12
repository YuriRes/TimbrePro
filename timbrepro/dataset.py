"""Geração do dataset: DI + parâmetros sorteados → som, pela mesma FxChain do tempo real.

A CNN aprende o caminho inverso (som → parâmetros), então cada exemplo é um trecho de DI
processado com um vetor de parâmetros conhecido. Não há rotulagem manual.
"""

from multiprocessing import Pool
from pathlib import Path

import numpy as np

from timbrepro.audio import read_mono
from timbrepro.chain import FxChain
from timbrepro.features import log_mel
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE

CLIP_S = 3  # duração do trecho que vira exemplo
PREROLL_S = 1  # áudio anterior ao trecho, para delay e reverb já estarem "cheios"
MIX_OFF_PROB = 0.3  # presets reais muitas vezes não usam delay ou reverb
PEAK = 0.9  # o volume da referência não diz nada sobre o timbre, então normalizamos

_DELAY_MIX = PARAM_NAMES.index("delay_mix")
_REVERB_MIX = PARAM_NAMES.index("reverb_mix")


def sample_params(rng):
    """Sorteia um vetor de parâmetros uniforme em [0, 1], às vezes sem delay ou reverb."""
    params = rng.uniform(0, 1, len(PARAM_NAMES))
    if rng.random() < MIX_OFF_PROB:
        params[_DELAY_MIX] = 0.0
    if rng.random() < MIX_OFF_PROB:
        params[_REVERB_MIX] = 0.0
    return params


def split_clips(audio, sr=SAMPLE_RATE, min_rms_db=-40.0):
    """Corta o DI em janelas de pré-rolagem + trecho, pulando trechos em silêncio."""
    window, hop = (PREROLL_S + CLIP_S) * sr, CLIP_S * sr
    clips = []
    for start in range(0, len(audio) - window + 1, hop):
        clip = audio[start:start + window]
        rms = np.sqrt(np.mean(clip[-hop:] ** 2))
        if 20 * np.log10(max(rms, 1e-12)) >= min_rms_db:
            clips.append(clip)
    return clips


def normalize_peak(audio, peak=PEAK):
    """Leva o pico a `peak`; silêncio fica zero. Treino e inferência usam o mesmo nível."""
    top = np.abs(audio).max()
    return audio * (peak / top) if top >= 1e-9 else np.zeros_like(audio)


def render_example(dry, params, sr=SAMPLE_RATE):
    """Processa a janela inteira e devolve só o trecho final, com pico normalizado."""
    wet = FxChain(params, sr).process(dry)[-CLIP_S * sr:]
    return normalize_peak(wet)


def load_di_clips(di_dir):
    """Lê todo .wav/.flac da pasta (recursivo) e junta os trechos de cada arquivo."""
    files = sorted(p for p in Path(di_dir).rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    return [clip for path in files for clip in split_clips(read_mono(path))]


_clips = []


def _init_worker(clips):
    global _clips
    _clips = clips


def _example(task):
    """Exemplo i: o clipe e os parâmetros saem só de (seed, i), em qualquer processo."""
    seed, i, keep_audio = task
    rng = np.random.default_rng([seed, i])
    dry = _clips[rng.integers(len(_clips))]
    params = sample_params(rng)
    wet = render_example(dry, params)
    return log_mel(wet).astype(np.float16), params.astype(np.float32), wet if keep_audio else None


def generate(clips, count, out_dir, seed=0, workers=4, shard_size=1000, save_audio=0,
             overwrite=False):
    """Grava shard_XXXX.npz (mels e params) e stats.npz (média e desvio dos mels).

    Sobras de uma geração anterior (maior ou interrompida) entrariam na validação e no teste,
    então recusa a pasta com shards ou stats, a menos que `overwrite` apague só esses arquivos.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    antigos = [*out_dir.glob("shard_*.npz"), *out_dir.glob("stats.npz")]
    if antigos and not overwrite:
        raise FileExistsError(f"{out_dir} já tem shards ou stats de outra geração; "
                              "use --overwrite para apagá-los e gerar de novo")
    for arquivo in antigos:
        arquivo.unlink()
    tasks = [(seed, i, i < save_audio) for i in range(count)]
    pool = None
    if workers == 1:
        _init_worker(clips)
        results = map(_example, tasks)
    else:
        pool = Pool(workers, _init_worker, (clips,))
        results = pool.imap(_example, tasks, chunksize=4)

    if save_audio:
        import soundfile as sf

        (out_dir / "audio").mkdir(exist_ok=True)
    total = total_sq = 0.0
    n_values = n_shards = 0
    mels, params = [], []

    def write_shard():
        nonlocal total, total_sq, n_values, n_shards
        shard = np.stack(mels)
        np.savez(out_dir / f"shard_{n_shards:04d}.npz", mels=shard, params=np.stack(params))
        n_shards += 1
        values = shard.astype(np.float64)
        total += values.sum()
        total_sq += (values ** 2).sum()
        n_values += values.size
        mels.clear()
        params.clear()

    try:
        for i, (mel, p, wet) in enumerate(results):
            if wet is not None:
                sf.write(out_dir / "audio" / f"exemplo_{i:04d}.wav", wet, SAMPLE_RATE,
                         subtype="PCM_24")
            mels.append(mel)
            params.append(p)
            if len(mels) == shard_size:
                write_shard()
        if mels:
            write_shard()
    finally:
        if pool is not None:
            pool.terminate()  # também em erro ou Ctrl+C, para não deixar processos órfãos
            pool.join()
    mean = total / n_values
    np.savez(out_dir / "stats.npz", mean=mean, std=np.sqrt(total_sq / n_values - mean ** 2))
