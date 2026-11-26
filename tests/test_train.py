import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from timbrepro.params import PARAM_NAMES
from timbrepro.train import ShardDataset, baseline_mae, main, mae_ponderado, split_shards


def _dados_sinteticos(pasta, shards=4, por_shard=2):
    rng = np.random.default_rng(0)
    for i in range(shards):
        np.savez(pasta / f"shard_{i:04d}.npz",
                 mels=rng.normal(-40, 10, (por_shard, 128, 282)).astype(np.float16),
                 params=rng.random((por_shard, 11)).astype(np.float32))
    np.savez(pasta / "stats.npz", mean=np.float32(-40), std=np.float32(10))
    return sorted(pasta.glob("shard_*.npz"))


def test_baseline_media_com_alvos_constantes_da_zero():
    treino = np.full((10, 11), 0.3)
    teste = np.full((5, 11), 0.3)
    r = baseline_mae(treino, teste)
    assert np.allclose(r["media"], 0)
    assert r["aleatorio"].shape == (11,)


def test_split_deterministico_e_disjunto():
    paths = [f"s{i}" for i in range(10)][::-1]
    tr, va, te = split_shards(paths)
    assert (len(tr), len(va), len(te)) == (8, 1, 1)
    assert sorted(tr + va + te) == sorted(paths)
    assert split_shards(paths) == (tr, va, te)


def test_split_com_poucos_shards():
    with pytest.raises(ValueError, match="shards"):
        split_shards(["a", "b"])


def test_dataset_formato_e_aumento(tmp_path):
    paths = _dados_sinteticos(tmp_path)
    stats = {"mean": -40.0, "std": 10.0}
    mel, p = ShardDataset(paths, stats, augment=True)[0]
    assert mel.shape == (1, 128, 282) and mel.dtype == torch.float32
    assert p.shape == (11,) and p.dtype == torch.float32
    mel2, _ = ShardDataset(paths, stats, augment=False)[0]
    assert abs(mel2.mean().item()) < 0.5


def test_uma_epoca_grava_checkpoint_e_predictor(tmp_path):
    from timbrepro.model import load_predictor

    dados, saida = tmp_path / "d", tmp_path / "out"
    dados.mkdir()
    _dados_sinteticos(dados)
    main(dados, saida, arch="cnn", epochs=1, batch=2)
    assert (saida / "cnn.pt").exists()
    mae = json.loads((saida / "cnn_mae.json").read_text())
    assert set(mae) == {"modelo", "media", "aleatorio"}
    assert set(mae["modelo"]) == set(PARAM_NAMES)
    predict, stats = load_predictor(saida / "cnn.pt")
    assert set(stats) == {"mean", "std"}
    y = predict(np.zeros((3, 1, 128, 282), np.float32))
    assert y.shape == (3, 11) and y.min() >= 0 and y.max() <= 1


def test_dataset_particionado_mede_test_in_e_test_out(tmp_path):
    dados, saida = tmp_path / "d", tmp_path / "out"
    for particao in ("train", "val", "test_in", "test_out"):
        (dados / particao).mkdir(parents=True)
        _dados_sinteticos(dados / particao, shards=1, por_shard=3)
    main(dados, saida, arch="cnn", epochs=1, batch=2)
    mae = json.loads((saida / "cnn_mae.json").read_text())
    assert set(mae) == {"test_in", "test_out"}
    assert set(mae["test_out"]) == {"modelo", "media", "aleatorio"}


def test_mae_ignora_parametros_de_mix_zerado():
    alvo = np.full((4, 11), 0.5)
    alvo[:, PARAM_NAMES.index("delay_mix")] = 0.0
    pred = alvo.copy()
    pred[:, PARAM_NAMES.index("delay_time")] = 0.9
    mae = mae_ponderado(pred, alvo)
    assert mae[PARAM_NAMES.index("delay_time")] == 0
    pred[:, PARAM_NAMES.index("drive_gain")] = 0.9
    assert mae_ponderado(pred, alvo)[PARAM_NAMES.index("drive_gain")] == pytest.approx(0.4)


def test_mae_pondera_pelo_mix_do_alvo():
    alvo = np.zeros((2, 11))
    alvo[:, PARAM_NAMES.index("reverb_mix")] = [1.0, 0.5]
    pred = alvo.copy()
    pred[:, PARAM_NAMES.index("reverb_size")] = [0.2, 0.8]
    esperado = (1.0 * 0.2 + 0.5 * 0.8) / 1.5
    assert mae_ponderado(pred, alvo)[PARAM_NAMES.index("reverb_size")] == pytest.approx(esperado)


def test_baseline_nao_pune_delay_sem_mix():
    treino = np.full((10, 11), 0.3)
    teste = np.full((5, 11), 0.3)
    teste[:, PARAM_NAMES.index("delay_mix")] = 0.0
    treino[:, PARAM_NAMES.index("delay_time")] = 0.9
    r = baseline_mae(treino, teste)
    assert r["media"][PARAM_NAMES.index("delay_time")] == 0


def test_sem_epocas_da_erro_claro(tmp_path):
    dados = tmp_path / "d"
    dados.mkdir()
    _dados_sinteticos(dados)
    with pytest.raises(RuntimeError, match="validação"):
        main(dados, tmp_path / "out", arch="cnn", epochs=0, batch=2)
