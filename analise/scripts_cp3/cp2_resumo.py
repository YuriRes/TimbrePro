import json
for a in ("cnn", "resnet"):
    m = json.load(open(f"checkpoints_cp2/{a}_mae.json", encoding="utf-8"))
    for p in ("test_in", "test_out"):
        d = m[p]["modelo"]
        print(a, p, "media=%.3f" % (sum(d.values()) / len(d)), " ".join(f"{k}={v:.3f}" for k, v in d.items()))
    e = json.load(open(f"analise/egfx_{a}.json", encoding="utf-8"))
    print(a, "EGFx:", "; ".join(f"{k}({v['parametro']}) subiu={v['fracao_subiu']:.2f} d={v['mediana_delta']:+.2f}" for k, v in e.items()))
