import sys
sys.path.insert(0, ".")
import numpy as np
from timbrepro.model import load_predictor
from timbrepro.onda import avalia_egfx

if __name__ == "__main__":
    pred, stats = load_predictor("checkpoints_cp2/cnn.pt")

    def fixo(mels):
        out = np.array(pred(mels), copy=True)
        out[:, 2] = 0.5
        return out

    fixo.saidas = None
    pedais = {k: v for k, v in __import__("timbrepro.validate_real", fromlist=["PEDAIS"]).PEDAIS.items()
              if v[0] == "distorção"}
    import timbrepro.validate_real as vr
    vr.PEDAIS = pedais
    r = avalia_egfx({"cp2": (pred, stats), "cp2_level05": (fixo, stats)}, "data/egfxset", {}, 100, 8)
    for p, por in r.items():
        print(p, {n: round(m["mrstft_db"], 2) for n, m in por.items()}, {n: round(m["ltas_db"], 2) for n, m in por.items()})
