"""Avaliação no nível do som: o que importa é como o preset previsto soa, não o erro em cada knob."""

from pathlib import Path

import numpy as np
from scipy.signal import get_window

from timbrepro.dataset import load_di_clips, read_window, render_example, split_clips
from timbrepro.features import log_mel
from timbrepro.params import PARAM_NAMES
from timbrepro.synth import synth_di

N_FFTS = (512, 1024, 2048)
EPS = 1e-8
METHODS = ("previsto", "media", "aleatorio")


def mel_l1(a, b):
    """Média de |log_mel(a) - log_mel(b)| em dB."""
    return float(np.mean(np.abs(log_mel(a) - log_mel(b))))


def _magnitude(x, n_fft):
    hop = n_fft // 4
    window = get_window("hann", n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    return np.abs(np.fft.rfft(frames * window, axis=1))


def mrstft(a, b):
    """STFT de múltiplas resoluções: convergência espectral + L1 do log da magnitude, somados."""
    total = 0.0
    for n_fft in N_FFTS:
        sa, sb = _magnitude(a, n_fft), _magnitude(b, n_fft)
        total += np.linalg.norm(sa - sb) / max(np.linalg.norm(sa), EPS)
        total += np.mean(np.abs(np.log(sa + EPS) - np.log(sb + EPS)))
    return float(total)


def evaluate(model_path, data_dir, di_dir, n=200):
    """Médias de mel_l1 e mrstft por método, contra a referência renderizada com o preset real."""
    from timbrepro.match import predict_params
    from timbrepro.model import load_predictor
    from timbrepro.train import is_partitioned, split_shards

    data_dir = Path(data_dir)
    if is_partitioned(data_dir):
        # dataset do manifesto: renderiza com o mesmo trecho de DI que gerou cada exemplo
        train = sorted((data_dir / "train").glob("shard_*.npz"))
        test = sorted((data_dir / "test_in").glob("shard_*.npz"))
        origens = np.concatenate([np.load(p)["clip_ids"] for p in test])[:n]
        caminhos = {p.stem: p for p in Path(di_dir or "data/di").rglob("*.flac")}

        def clip_de(i):
            rid, start = str(origens[i]).rsplit("@", 1)
            return read_window(caminhos[rid], int(start))
    else:
        train, _, test = split_shards(sorted(data_dir.glob("shard_*.npz")))
        clips = load_di_clips(di_dir) if di_dir else split_clips(synth_di())

        def clip_de(i):
            return clips[np.random.default_rng([0, i]).integers(len(clips))]
    real = np.concatenate([np.load(p)["params"] for p in test])[:n].astype(np.float64)
    mean = np.concatenate([np.load(p)["params"] for p in train]).astype(np.float64).mean(axis=0)
    predict, stats = load_predictor(model_path)
    random = np.random.default_rng(0).random((len(real), len(PARAM_NAMES)))

    scores = {m: {"mel_l1": [], "mrstft": []} for m in METHODS}
    for i, params in enumerate(real):
        clip = clip_de(i)
        ref = render_example(clip, params)
        guess = {"previsto": predict_params(predict, stats, [ref]), "media": mean,
                 "aleatorio": random[i]}
        for method, p in guess.items():
            out = render_example(clip, np.clip(p, 0, 1))
            scores[method]["mel_l1"].append(mel_l1(ref, out))
            scores[method]["mrstft"].append(mrstft(ref, out))
    return {m: {k: float(np.mean(v)) for k, v in s.items()} for m, s in scores.items()}
