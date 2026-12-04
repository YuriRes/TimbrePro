import json, sys
from pathlib import Path
r = {}
for f in sys.argv[1:]:
    if Path(f).exists():
        r.update({k: v for k, v in json.load(open(f, encoding="utf-8")).items() if k not in r})
nomes = list(r)
def g(n, k, fmt="{:.3f}"):
    v = r[n].get(k)
    return fmt.format(v) if isinstance(v, (int, float)) else "-"
print("modelo | mae8_out | mae8_degr | acc_delay_out | acc_reverb_out | egfx_onda | dist | delay | reverb | mus_ltas | mus_matcheq | egfx_dir_reverb(min) | delay_on BiB/Par | reverb_on BiB/Par")
for n in nomes:
    d = r[n]
    tipo = d.get("egfx_onda_por_tipo", {})
    direc = d.get("egfx_direcao", {})
    rev = min([direc[k] for k in ("Plate Reverb", "Hall Reverb", "Spring Reverb") if k in direc], default=None)
    ch = d.get("chaves_musicas", {})
    dl = "/".join(f"{ch[m]['delay_on']:.2f}" for m in ("back_in_black", "paranoid") if m in ch) or "-"
    rv = "/".join(f"{ch[m]['reverb_on']:.2f}" for m in ("back_in_black", "paranoid") if m in ch) or "-"
    print(n, "|", g(n, "mae8_test_out"), "|", g(n, "mae8_test_degradado"), "|", g(n, "acc_delay_on_test_out"), "|",
          g(n, "acc_reverb_on_test_out"), "|", g(n, "egfx_onda", "{:.2f}"), "|",
          " | ".join(f"{tipo.get(t, float('nan')):.2f}" for t in ("distorcao", "delay", "reverb")), "|",
          g(n, "musicas_ltas", "{:.2f}"), "|", g(n, "musicas_ltas_matcheq", "{:.2f}"), "|",
          f"{rev:.2f}" if rev is not None else "-", "|", dl, "|", rv)
    if ch:
        print("   chaves todas:", {m: (v["delay_on"], v["reverb_on"]) for m, v in ch.items()})
