import json

import numpy as np
import pytest
import soundfile as sf

from timbrepro.dataset import generate_partitions, load_partition
from timbrepro.params import SAMPLE_RATE as SR


def _ruido(segundos, seed):
    return 0.1 * np.random.default_rng(seed).uniform(-1, 1, int(segundos * SR))


@pytest.fixture(scope="module")
def gerado(tmp_path_factory):
    """Manifesto falso com 4 partições; treino com um arquivo musical e um de exercício."""
    raiz = tmp_path_factory.mktemp("parts")
    linhas = []
    for i, (particao, conteudo) in enumerate([("train", "musica"), ("train", "acorde"),
                                              ("val", "acorde"), ("test_in", "escala"),
                                              ("test_out", "musica")]):
        rid = f"arq{i}"
        (raiz / "di" / "fonte").mkdir(parents=True, exist_ok=True)
        sf.write(raiz / "di" / "fonte" / f"{rid}.flac", _ruido(10, i), SR, subtype="PCM_24")
        linhas.append({"id": rid, "fonte": "fonte", "conteudo": conteudo, "particao": particao})
    meta = generate_partitions(linhas, raiz / "di", raiz / "dataset", train_count=8, eval_count=3,
                               workers=1, shard_size=4, musical_share=1.0)
    return raiz, linhas, meta


def _ids(pasta):
    return [str(i) for p in sorted(pasta.glob("shard_*.npz")) for i in np.load(p)["clip_ids"]]


def test_uma_pasta_por_particao_com_meta(gerado):
    raiz, _, meta = gerado
    for particao in ("train", "val", "test_in", "test_out"):
        assert (raiz / "dataset" / particao / "stats.npz").exists()
    assert json.loads((raiz / "dataset" / "meta.json").read_text(encoding="utf-8")) == meta
    assert meta["particoes"]["train"]["exemplos"] == 8


def test_trechos_nao_cruzam_particoes(gerado):
    raiz, _, _ = gerado
    treino = {i.split("@")[0] for i in _ids(raiz / "dataset" / "train")}
    for particao in ("val", "test_in", "test_out"):
        assert not treino & {i.split("@")[0] for i in _ids(raiz / "dataset" / particao)}


def test_musical_share_1_so_usa_musica_no_treino(gerado):
    raiz, _, _ = gerado
    assert {i.split("@")[0] for i in _ids(raiz / "dataset" / "train")} == {"arq0"}


def test_stats_das_outras_particoes_e_o_do_treino(gerado):
    raiz, _, _ = gerado
    treino = np.load(raiz / "dataset" / "train" / "stats.npz")
    for particao in ("val", "test_in", "test_out"):
        s = np.load(raiz / "dataset" / particao / "stats.npz")
        assert float(s["mean"]) == float(treino["mean"]) and float(s["std"]) == float(treino["std"])


def test_load_partition_le_janelas_do_disco(gerado):
    raiz, linhas, _ = gerado
    refs, ids, musical = load_partition(linhas, raiz / "di", "train")
    assert len(refs) == len(ids) == len(musical) == 6  # 10 s → 3 janelas por arquivo
    assert musical.sum() == 3 and ids[0] == "arq0@0"


def test_particao_vazia_da_erro_claro(tmp_path):
    with pytest.raises(ValueError, match="rode o split"):
        generate_partitions([], tmp_path, tmp_path / "out", 2, 2, workers=1)
