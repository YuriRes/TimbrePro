import json

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from timbrepro.cp3 import avalia
from timbrepro.model import TimbreCNN
from timbrepro.params import SAMPLE_RATE as SR
from timbrepro.saidas import SAIDAS


def test_avalia_junta_modelos_musicas_e_escuta(tmp_path):
    torch.manual_seed(0)
    torch.save({"state_dict": TimbreCNN().state_dict(), "stats": {"mean": -40.0, "std": 10.0},
                "arch": "cnn", "saidas": list(SAIDAS)}, tmp_path / "cp3.pt")
    torch.save({"state_dict": TimbreCNN(11).state_dict(), "stats": {"mean": -40.0, "std": 10.0},
                "arch": "cnn"}, tmp_path / "cp2.pt")
    (tmp_path / "musicas").mkdir()
    rng = np.random.default_rng(0)
    for nome in ("a", "b"):
        sf.write(tmp_path / "musicas" / f"{nome}.wav", rng.normal(0, 0.1, 7 * SR), SR)
    sf.write(tmp_path / "di.wav", rng.normal(0, 0.1, 3 * SR), SR)
    (tmp_path / "ds" / "train").mkdir(parents=True)
    np.savez(tmp_path / "ds" / "train" / "shard_0000.npz", params=np.full((4, 11), 0.5))
    (tmp_path / "mae.json").write_text(json.dumps({"test_in": {}}))

    out = tmp_path / "results" / "cp3.json"
    r = avalia(tmp_path / "cp3.pt", out, modelo_cp2=tmp_path / "cp2.pt", mae=tmp_path / "mae.json",
               pasta_musicas=tmp_path / "musicas", separa=False, di_escuta=tmp_path / "di.wav",
               data_dir=tmp_path / "ds")
    assert json.loads(out.read_text(encoding="utf-8")) == r
    assert set(r["musicas"]) == {"a", "b"} and set(r["musicas"]["a"]) == {"cp3", "cp2"}
    assert set(r["musicas"]["a"]["cp3"]["chaves"]) == {"delay_on", "reverb_on"}
    assert r["musicas"]["a"]["cp2"]["chaves"] == {}
    assert sorted(r["escuta"]["chave"]["a"].values()) == ["cp2", "cp3", "medio"]
    assert (tmp_path / "results" / "cp3" / "escuta" / "a_C.wav").exists()
    assert (tmp_path / "results" / "cp3" / "presets" / "cp2" / "b.json").exists()
    assert r["erro_por_saida"] == {"test_in": {}}
