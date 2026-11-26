import numpy as np
import pytest

from timbrepro.dataset import render_example, split_clips
from timbrepro.evaluate import evaluate, mel_l1, mrstft
from timbrepro.synth import synth_di


def _clip():
    return split_clips(synth_di())[0]


def test_distancia_de_um_sinal_para_ele_mesmo_e_zero():
    x = render_example(_clip(), np.full(11, 0.5))
    assert mel_l1(x, x) == 0
    assert mrstft(x, x) == 0


def test_overdrive_pesado_esta_mais_longe_do_seco_que_eq_leve():
    clip = _clip()
    # Ordem: drive(gain, tone, level), eq(low, mid, high), delay(time, fb, mix), reverb(size, mix).
    # Seco = drive no mínimo, EQ neutra (0.5), sem delay nem reverb.
    seco = np.array([0, .5, .5, .5, .5, .5, .3, 0, 0, .3, 0])
    eq_leve = seco.copy()
    eq_leve[3] = 0.6  # só um pouco mais de graves
    saturado = seco.copy()
    saturado[0] = 1.0  # ganho máximo de overdrive
    ref = render_example(clip, seco)
    leve, pesado = render_example(clip, eq_leve), render_example(clip, saturado)
    assert mel_l1(ref, pesado) > mel_l1(ref, leve)
    assert mrstft(ref, pesado) > mrstft(ref, leve)


def test_evaluate_devolve_os_tres_metodos(tmp_path):
    pytest.importorskip("torch")
    from timbrepro.train import main

    dados, saida = tmp_path / "d", tmp_path / "out"
    dados.mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        np.savez(dados / f"shard_{i:04d}.npz",
                 mels=rng.normal(-40, 10, (2, 128, 282)).astype(np.float16),
                 params=rng.random((2, 11)).astype(np.float32))
    np.savez(dados / "stats.npz", mean=np.float32(-40), std=np.float32(10))
    main(dados, saida, arch="cnn", epochs=1, batch=2)
    r = evaluate(saida / "cnn.pt", dados, None, n=2)
    assert set(r) == {"previsto", "media", "aleatorio"}
    for metricas in r.values():
        assert set(metricas) == {"mel_l1", "mrstft"}
        assert all(np.isfinite(v) for v in metricas.values())


def test_evaluate_particionado_usa_o_trecho_de_origem(tmp_path):
    pytest.importorskip("torch")
    import soundfile as sf

    from timbrepro.dataset import generate_partitions
    from timbrepro.params import SAMPLE_RATE
    from timbrepro.train import main

    di = tmp_path / "di" / "fonte"
    di.mkdir(parents=True)
    linhas = []
    for i, particao in enumerate(("train", "val", "test_in")):
        audio = 0.1 * np.random.default_rng(i).uniform(-1, 1, 7 * SAMPLE_RATE)
        sf.write(di / f"arq{i}.flac", audio, SAMPLE_RATE, subtype="PCM_24")
        linhas.append({"id": f"arq{i}", "fonte": "fonte", "conteudo": "musica", "particao": particao})
    dados, saida = tmp_path / "dataset", tmp_path / "out"
    generate_partitions(linhas, tmp_path / "di", dados, train_count=4, eval_count=2, workers=1,
                        shard_size=2)
    main(dados, saida, arch="cnn", epochs=1, batch=2)
    r = evaluate(saida / "cnn.pt", dados, tmp_path / "di", n=2)
    assert set(r) == {"previsto", "media", "aleatorio"}
    assert all(np.isfinite(v) for m in r.values() for v in m.values())
