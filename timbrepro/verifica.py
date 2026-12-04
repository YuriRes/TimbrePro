"""Verificação da Blackbox antes de tocar: `python -m timbrepro verifica` e o painel usam isto.

Cada item devolve ok, o que foi medido e, se falhou, a correção numa linha:
1. a interface aparece pelo nome (USB-Audio) em WASAPI, com entrada e saída;
2. nenhum outro `timbrepro live` esquecido está segurando a interface;
3. o modo exclusivo a 44,1 kHz com bloco 256 abre e roda sem xrun (com um bipe de teste);
4. mede o chiado com a guitarra parada e ajusta por ele os limiares do noise gate;
5. uma nota tocada chega com nível bom e sem clipar;
6. a latência: a reportada pelo driver e a medida em loopback (38,5 ms neste PC).
"""

import json
import os
import re
import subprocess
import sys
import time

import numpy as np

DEVICE = "USB-Audio"
SR = 44100
BLOCO = 256
LATENCIA_MEDIDA_MS = 38.5  # ida e volta medida em loopback, exclusivo, 44,1 kHz, bloco 256
# Acima disso o gate engoliria a dinâmica: a guitarra chega com picos perto de −20 dBFS crus.
GATE_ABRE_MAX_DB = -36.0


def _sd():
    import sounddevice as sd
    sd.default.extra_settings = sd.WasapiSettings(exclusive=True)
    return sd


def _item(nome, ok, medido, correcao=""):
    return {"item": nome, "ok": bool(ok), "medido": medido, "correcao": "" if ok else correcao}


def acha_interface(sd=None):
    """(entrada, saída) da Blackbox em WASAPI, ou None."""
    from timbrepro.live import resolve_device
    sd = sd or _sd()
    try:
        return resolve_device(DEVICE, sd.query_devices(), sd.query_hostapis(), "WASAPI")
    except ValueError:
        return None


def _processos():
    """{pid: (pai, linha de comando)} de todos os processos (Windows)."""
    if os.name != "nt":
        return {}
    cmd = ("Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.CommandLine)\" }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                           timeout=30, encoding="utf-8", errors="replace")
    except Exception:
        return {}
    tabela = {}
    for linha in r.stdout.splitlines():
        partes = linha.split("\t", 2)
        if len(partes) == 3 and partes[0].isdigit() and partes[1].isdigit():
            tabela[int(partes[0])] = (int(partes[1]), partes[2])
    return tabela


def processos_live():
    """Lives rodando: {"esquecidos": [...], "terminal": [...]}, um PID por live.

    O python do .venv abre um filho com a mesma linha de comando; conta-se só o de cima. Esquecido
    é o live cujo pai já morreu (o painel caiu ou foi fechado com ele tocando): segura a Blackbox em
    modo exclusivo e ninguém mais consegue abri-la. Os outros foram abertos por alguém num
    terminal ou por um painel vivo.
    """
    tabela = _processos()
    eh_live = {pid for pid, (_, cmd) in tabela.items()
               if re.search(r"timbrepro\s+live\b", cmd or "") and pid != os.getpid()}
    topo = [pid for pid in eh_live if tabela[pid][0] not in eh_live]
    esquecidos = [pid for pid in topo if tabela[pid][0] not in tabela]
    return {"esquecidos": sorted(esquecidos), "terminal": sorted(set(topo) - set(esquecidos))}


def encerra_processos(pids):
    for pid in pids:  # /T leva junto o filho que o python do .venv abre
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def _erro_abrir(erro):
    texto = str(erro)
    if any(c in texto for c in ("-9985", "-9996", "Unanticipated host error", "-9999")):
        return ("a Blackbox está ocupada: feche DAW, navegador tocando áudio ou outro live, "
                "ou rode `python -m timbrepro verifica --liberar`")
    if any(c in texto for c in ("-9984", "-9997", "-9986")):
        return ("o Windows recusou 44,1 kHz exclusivo: em Som > USB-Audio > Propriedades > Avançado, "
                "escolha 44100 Hz e marque as duas caixas de modo exclusivo")
    return texto


def roda_stream(segundos, bipe=True, ao_bloco=None):
    """Abre a Blackbox como o live abre e devolve (entrada gravada, info). O bipe sai no início."""
    sd = _sd()
    dev = acha_interface(sd)
    if dev is None:
        raise RuntimeError("Blackbox não encontrada")
    n_total = int(segundos * SR)
    gravado = np.zeros(n_total, dtype=np.float32)
    t = np.arange(int(0.4 * SR)) / SR
    tom = (0.1 * np.sin(2 * np.pi * 880 * t) * np.minimum(1, np.minimum(t, t[::-1]) / 0.02)) if bipe else np.zeros(0)
    st = {"pos": 0, "xruns": 0, "pior_ms": 0.0, "blocos": 0, "pico": 0.0}

    def cb(indata, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        if status:
            st["xruns"] += 1
        p = st["pos"]
        k = min(frames, n_total - p)
        if k > 0:
            gravado[p:p + k] = indata[:k, 0]
        saida = np.zeros(frames)
        trecho = tom[p:p + frames]
        saida[:len(trecho)] = trecho
        outdata[:] = saida[:, None]
        st["pos"] += frames
        st["blocos"] += 1
        st["pico"] = max(st["pico"], float(np.abs(indata[:, 0]).max()))
        st["pior_ms"] = max(st["pior_ms"], (time.perf_counter() - t0) * 1000)

    with sd.Stream(samplerate=SR, blocksize=BLOCO, device=dev, channels=(1, 2), dtype="float32",
                   latency="low", callback=cb) as stream:
        latencia = sum(stream.latency) * 1000
        while st["pos"] < n_total:  # o aviso sai daqui, nunca de dentro do callback de áudio
            time.sleep(0.1)
            if ao_bloco:
                pico, st["pico"] = st["pico"], 0.0
                ao_bloco(st["pos"] / SR, pico)
    return gravado, {"latencia_reportada_ms": round(latencia, 1), "xruns": st["xruns"],
                     "pior_bloco_ms": round(st["pior_ms"], 2), "blocos": st["blocos"], "device": dev}


def _db(x):
    return float(10 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-20))


def mede_entrada(segundos):
    """(RMS, pico) em dBFS da entrada crua, sem bipe."""
    x, _ = roda_stream(segundos, bipe=False)
    return _db(x[int(0.2 * SR):]), float(20 * np.log10(np.abs(x).max() + 1e-12))


def verifica(bipe=True, silencio_s=1.5, nota_s=3.0, liberar=False, aviso=print, salvar_gate=True):
    """Roda o checklist inteiro. `aviso(evento)` recebe cada passo (para o painel mostrar)."""
    from timbrepro.calibracao import ARQUIVO
    from timbrepro.gate import envelope_pico_db, limiares_do_chiado

    itens = []

    def add(item):
        itens.append(item)
        aviso({"tipo": "item", **item})

    sd = _sd()
    dev = acha_interface(sd)
    nomes = sd.query_devices()
    add(_item("Blackbox conectada", dev is not None,
              f"entrada {dev[0]} e saída {dev[1]}: {nomes[dev[1]]['name']}" if dev else "nenhum USB-Audio em WASAPI",
              "ligue o cabo USB da Blackbox e feche e abra o painel de novo"))
    if dev is None:
        return itens

    lives = processos_live()
    if lives["esquecidos"] and liberar:
        encerra_processos(lives["esquecidos"])
        aviso({"tipo": "info", "texto": f"encerrei {len(lives['esquecidos'])} live(s) esquecido(s)"})
        time.sleep(0.5)
        lives = processos_live()
    ocupado = lives["esquecidos"] + lives["terminal"]
    add(_item("Nenhum outro live segurando a Blackbox", not ocupado,
              "nenhum" if not ocupado else
              f"{len(lives['esquecidos'])} esquecido(s), {len(lives['terminal'])} aberto(s) num terminal ou painel",
              "feche o live do terminal (Enter nele) ou o outro painel" if lives["terminal"] else
              "rode `python -m timbrepro verifica --liberar` (o botão Verificar do painel já libera)"))
    if ocupado:
        aviso({"tipo": "fim", "ok": False})
        return itens  # abrir agora só daria "ocupada"

    inicio_nota = 0.4 + silencio_s
    total = inicio_nota + nota_s
    aviso({"tipo": "fase", "fase": "silencio", "texto": "Não toque: medindo o chiado", "duracao_s": inicio_nota})
    ultimo = {"fase": "silencio"}

    def ao_bloco(t, pico):
        if ultimo["fase"] == "silencio" and t >= inicio_nota:
            ultimo["fase"] = "nota"
            aviso({"tipo": "fase", "fase": "nota", "texto": "Agora toque uma nota forte e deixe soar", "duracao_s": nota_s})
        aviso({"tipo": "nivel", "t": round(t, 2), "db": round(20 * np.log10(pico + 1e-12), 1)})

    try:
        x, info = roda_stream(total, bipe=bipe, ao_bloco=ao_bloco)
    except Exception as erro:
        add(_item("Modo exclusivo 44,1 kHz abre", False, type(erro).__name__, _erro_abrir(erro)))
        return itens
    add(_item("Modo exclusivo 44,1 kHz abre", info["xruns"] == 0 and info["blocos"] > 0,
              f"{info['blocos']} blocos, {info['xruns']} xruns, pior bloco {info['pior_bloco_ms']} ms de "
              f"{1000 * BLOCO / SR:.1f}", "feche programas pesados; se continuar, reinicie a Blackbox"))

    silencio = x[int(0.6 * SR):int(inicio_nota * SR)]  # pula o bipe e o eco dele
    chiado = _db(silencio)
    env = envelope_pico_db(silencio, SR)
    abre, fecha = limiares_do_chiado(env)
    silencio_de_verdade = env < -30  # tocando durante a medição: não recalibra o gate
    dados = json.loads(ARQUIVO.read_text(encoding="utf-8")) if ARQUIVO.exists() else {}
    if salvar_gate and silencio_de_verdade:
        dados.update(gate_abre_db=round(abre, 1), gate_fecha_db=round(fecha, 1),
                     chiado_rms_db=round(chiado, 1), chiado_envelope_db=round(env, 1))
        dados.pop("gate_db", None)
        ARQUIVO.parent.mkdir(parents=True, exist_ok=True)
        ARQUIVO.write_text(json.dumps(dados, indent=2), encoding="utf-8")
    add(_item("Chiado e noise gate", silencio_de_verdade and abre <= GATE_ABRE_MAX_DB,
              f"chiado {chiado:.1f} dBFS (picos {env:.1f}) na entrada crua; gate abre em {abre:.0f} e "
              f"fecha em {fecha:.0f} dBFS" + ("" if silencio_de_verdade else " (não salvo: havia som)"),
              "não toque durante a primeira parte e rode de novo" if not silencio_de_verdade else
              "chiado alto: suba o ganho da Blackbox e baixe o do software (calibrate), "
              "use o volume da guitarra no máximo e afaste o cabo de fontes e celulares"))

    nota = x[int(inicio_nota * SR):]
    pico = float(20 * np.log10(np.abs(nota).max() + 1e-12))
    ativo = nota[np.abs(nota) > 10 ** ((chiado + 12) / 20)]
    sinal_ok = pico > abre + 12 and pico > -40
    add(_item("Sinal da guitarra na entrada", sinal_ok and pico < -0.5,
              f"pico {pico:.1f} dBFS (o gate abre em {abre:.0f}; o bom é passar de {abre + 12:.0f})",
              ("a nota clipou: abaixe o ganho da Blackbox e rode `python -m timbrepro calibrate`" if pico >= -0.5 else
               "não chegou nota: confira o cabo, a entrada (Hi-Z) e o volume da guitarra")))

    add(_item("Latência estimada", info["latencia_reportada_ms"] < 80,
              f"driver reporta {info['latencia_reportada_ms']} ms; medida em loopback {LATENCIA_MEDIDA_MS} ms "
              f"(é a descontada no tocar junto)", "latência alta: confira se o bloco é 256 e o modo exclusivo"))
    if bipe:
        aviso({"tipo": "pergunta", "texto": "Você ouviu um bipe no fone no começo do teste?"})
    aviso({"tipo": "fim", "ok": all(i["ok"] for i in itens), "len_ativo": int(len(ativo))})
    return itens


def main(args):
    def aviso(ev):
        if args.json:
            print(json.dumps(ev, ensure_ascii=False), flush=True)
            return
        if ev["tipo"] == "item":
            print(f"{'OK  ' if ev['ok'] else 'FALHA'} {ev['item']}: {ev['medido']}")
            if not ev["ok"]:
                print(f"      → {ev['correcao']}")
        elif ev["tipo"] in ("fase", "info"):
            print(f"\n>>> {ev['texto']}")
        elif ev["tipo"] == "nivel" and not args.json:
            barra = "#" * max(0, int((ev["db"] + 70) / 2))
            print(f"\r  nível {ev['db']:6.1f} dBFS {barra:<35}", end="", flush=True)
        elif ev["tipo"] == "pergunta" and not args.json:
            print()

    itens = verifica(bipe=not args.sem_bipe, liberar=args.liberar, aviso=aviso)
    if not args.json:
        print()
        if not args.sem_bipe:
            resposta = input("Ouviu um bipe no fone no começo? [s/n] ").strip().lower()
            ok = resposta.startswith("s")
            print(f"{'OK  ' if ok else 'FALHA'} Saída no fone")
            if not ok:
                print("      → confira o fone na saída da Blackbox e o volume de fone dela")
        falhas = [i for i in itens if not i["ok"]]
        print("\nTudo certo para tocar." if not falhas else f"\n{len(falhas)} item(ns) para corrigir.")
    return 0 if all(i["ok"] for i in itens) else 1
