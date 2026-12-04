import json
r = json.load(open("results/cp3_onda.json", encoding="utf-8"))
nomes = ["seco", "medio", "cp2", "planoB", "cp3"]
for m in ("mrstft_db", "ltas_db"):
    print("EGFx", m, "|", " | ".join(nomes))
    tot = {n: [] for n in nomes}
    for pedal, por in r["egfxset"].items():
        print(f"{pedal:14s}", " ".join(f"{por[n][m]:6.2f}" for n in nomes), "notas", por["cp3"]["notas"])
        for n in nomes:
            tot[n].append(por[n][m])
    print(f"{'MEDIA':14s}", " ".join(f"{sum(v)/len(v):6.2f}" for v in tot.values()))
for m in ("ltas_db", "centroide_oitavas"):
    print("MUS", m, "|", " | ".join(nomes))
    tot = {n: [] for n in nomes}
    for mus, por in r["musicas"].items():
        print(f"{mus:16s}", " ".join(f"{por[n][m]:6.2f}" for n in nomes))
        for n in nomes:
            tot[n].append(por[n][m])
    print(f"{'MEDIA':16s}", " ".join(f"{sum(v)/len(v):6.2f}" for v in tot.values()))
