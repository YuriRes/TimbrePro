"""Painel local: ouvir os trechos reais, comparar presets, tocar ao vivo e adicionar músicas.

`python -m timbrepro painel` sobe um servidor em http://localhost:8765 e abre o navegador. Tudo
roda no próprio PC: o áudio ao vivo é o mesmo `live` da linha de comando, num processo à parte,
e o pipeline de música nova é o mesmo do `match` (Demucs → CNN → preset).
"""

import json
import os
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from timbrepro.params import PARAM_NAMES, SAMPLE_RATE

RAIZ = Path(".")
MUSICAS = [RAIZ / "data" / "musicas", RAIZ / "data" / "musicas_novas"]
SEPARADO = RAIZ / "data" / "separado"
PRESETS = [RAIZ / "results" / "cp3" / "presets", RAIZ / "results" / "painel" / "presets"]
NOVOS = RAIZ / "results" / "painel" / "presets"
CACHE = RAIZ / "results" / "painel" / "cache"
GRAVACOES = RAIZ / "results" / "gravacoes"
# O mesmo DI do teste de escuta do avalia-cp3, para as prévias serem comparáveis com ele.
DI = RAIZ / "data" / "di" / "idmt" / "idmt_d4_careersg_fast_classical_1_80BPM.flac"
MODELOS = {"cp3": RAIZ / "checkpoints" / "cp3" / "cnn.pt", "cp2": RAIZ / "checkpoints_cp2" / "cnn.pt"}
# Ordem de exibição: o primeiro é o padrão do painel.
CONJUNTOS = {
    "cp3_delay_limitado": "CP3, delay limitado (padrão)",
    "cp3": "CP3, saída original da CNN",
    "cp2": "CP2",
}
EXTENSOES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
TRECHO_S = 20
PAGINA = Path(__file__).with_name("painel.html")
# A página antiga, com pedais, espectro e adicionar música; é a do artefato estático.
PAGINA_COMPLETA = Path(__file__).with_name("painel_completo.html")


# ---------------------------------------------------------------- músicas e áudio

def _musicas():
    achadas = {}
    for pasta in MUSICAS:
        if pasta.exists():
            for p in sorted(pasta.iterdir()):
                if p.suffix.lower() in EXTENSOES:
                    achadas.setdefault(p.stem, p)
    return achadas


def _stem(nome):
    from timbrepro.match import DEMUCS_MODEL
    return SEPARADO / DEMUCS_MODEL / nome / "guitar.wav"


def _preset_path(nome, conjunto):
    for raiz in PRESETS:
        p = raiz / conjunto / f"{nome}.json"
        if p.exists():
            return p
    return None


def _ler_preset(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["params"]


def _chaves(nome):
    p = NOVOS / "chaves" / f"{nome}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _inicio_trecho(nome):
    """Início (s) dos TRECHO_S segundos em que a guitarra separada está mais forte."""
    CACHE.mkdir(parents=True, exist_ok=True)
    marca = CACHE / f"{nome}_trecho.json"
    if marca.exists():
        return json.loads(marca.read_text())["inicio_s"]
    from timbrepro.audio import read_mono
    stem = _stem(nome)
    inicio = 0.0
    if not stem.exists():
        return inicio  # sem stem ainda: começo da música, e nada fica gravado
    if True:
        g = read_mono(stem)
        seg = SAMPLE_RATE
        energia = np.array([np.mean(g[i:i + seg] ** 2) for i in range(0, len(g) - seg, seg)])
        n = TRECHO_S
        if len(energia) > n:
            soma = np.convolve(energia, np.ones(n), "valid")
            inicio = float(np.argmax(soma))
    marca.write_text(json.dumps({"inicio_s": inicio}))
    return inicio


def _audio(nome, tipo, conjunto=None):
    """Gera (uma vez) e devolve o caminho do WAV: trecho da mix, do stem ou a prévia do preset."""
    import soundfile as sf

    from timbrepro.audio import read_mono

    CACHE.mkdir(parents=True, exist_ok=True)
    if tipo == "preset":
        preset = _preset_path(nome, conjunto)
        if preset is None:
            raise FileNotFoundError(f"sem preset {conjunto} para {nome}")
        destino = CACHE / f"{nome}__{conjunto}.wav"
        if destino.exists() and destino.stat().st_mtime >= preset.stat().st_mtime:
            return destino
        from timbrepro.chain import FxChain
        from timbrepro.params import load_preset
        from timbrepro.prepare import normalize_level
        seco, _ = normalize_level(read_mono(DI)[:TRECHO_S * SAMPLE_RATE])
        som = FxChain(load_preset(preset)).process(np.concatenate([seco, np.zeros(2 * SAMPLE_RATE)]))
        som = som * (0.5 / max(np.abs(som).max(), 1e-9))
        sf.write(destino, som.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        return destino
    if tipo == "di":
        destino = CACHE / "di_seco.wav"
        if not destino.exists():
            from timbrepro.prepare import normalize_level
            seco, _ = normalize_level(read_mono(DI)[:TRECHO_S * SAMPLE_RATE])
            sf.write(destino, (seco * (0.5 / max(np.abs(seco).max(), 1e-9))).astype(np.float32),
                     SAMPLE_RATE, subtype="PCM_16")
        return destino
    if tipo == "gravacao":
        pasta = GRAVACOES / Path(conjunto or "").name
        arq = pasta / "saida.wav"
        if not arq.exists():
            raise FileNotFoundError(f"gravação {conjunto} não encontrada")
        return arq
    if tipo == "gravacao_mix":
        arq = GRAVACOES / Path(conjunto or "").name / "mix.wav"
        if not arq.exists():
            raise FileNotFoundError(f"gravação {conjunto} não encontrada")
        return arq
    origem = {"mix": _musicas()[nome], "guitarra": _stem(nome), "acomp": _stem(nome).with_name("no_guitar.wav")}[tipo]
    if not Path(origem).exists():
        raise FileNotFoundError(f"{origem} não existe")
    inicio_s = _inicio_trecho(nome)
    destino = CACHE / f"{nome}__{tipo}_{int(inicio_s)}.wav"
    if destino.exists():
        return destino
    inicio = int(inicio_s * SAMPLE_RATE)
    x = read_mono(origem)[inicio:inicio + TRECHO_S * SAMPLE_RATE]
    x = x * (0.8 / max(np.abs(x).max(), 1e-9))
    sf.write(destino, x.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    return destino


def _onda(caminho, pontos=900):
    """Envelope mín/máx para desenhar e o LTAS (a mesma métrica do relatório, em onda.py)."""
    import soundfile as sf

    from timbrepro.onda import ltas

    x, _ = sf.read(caminho, dtype="float64")
    passo = max(1, len(x) // pontos)
    corte = x[:passo * (len(x) // passo)].reshape(-1, passo)
    return {"min": np.round(corte.min(axis=1), 3).tolist(), "max": np.round(corte.max(axis=1), 3).tolist(),
            "ltas": np.round(ltas(x), 2).tolist(), "duracao": len(x) / SAMPLE_RATE}


def _gravacoes(nome):
    """Gravações de tocar junto desta música, da mais nova para a mais antiga."""
    if not GRAVACOES.exists():
        return []
    achadas = []
    for pasta in sorted(GRAVACOES.iterdir(), reverse=True):
        info = pasta / "info.json"
        if not info.exists():
            info = pasta / "pedido.json"  # gravação livre: só o pedido do painel
        if (pasta / "saida.wav").exists() and info.exists():
            dados = json.loads(info.read_text(encoding="utf-8"))
            if dados.get("musica") == nome:
                achadas.append({"pasta": pasta.name, "preset": Path(dados.get("preset", "")).parent.name,
                                "junto": "trecho" in dados, "tem_mix": (pasta / "mix.wav").exists()})
    return achadas


def estado_musicas():
    lista = []
    for nome, caminho in _musicas().items():
        presets = {}
        for conjunto in CONJUNTOS:
            p = _preset_path(nome, conjunto)
            if p:
                presets[conjunto] = {"params": _ler_preset(p), "arquivo": str(p)}
        tem_stem = _stem(nome).exists()
        lista.append({"nome": nome, "arquivo": str(caminho), "tem_stem": tem_stem, "gravacoes": _gravacoes(nome),
                      "inicio_s": _inicio_trecho(nome) if tem_stem else 0.0,
                      "presets": presets, "chaves": _chaves(nome)})
    return lista


# ---------------------------------------------------------------- live

# O live do painel é sempre o mesmo: a Blackbox pelo nome (os números mudam quando outro fone é
# ligado), WASAPI exclusivo a 44,1 kHz e bloco 256, onde a ida e volta medida foi 38,5 ms.
LIVE_DEVICE = "USB-Audio"
LIVE_SR = 44100
LIVE_BLOCO = 256
LIVE_GATE_DB = -50.0
LIVE_LATENCIA_MS = 38.5
_BLACKBOX = {"quando": 0.0, "estado": None}


def blackbox():
    """A Blackbox está ligada? Consulta num processo à parte, que o PortAudio guarda a lista do início."""
    if time.time() - _BLACKBOX["quando"] < 5 and _BLACKBOX["estado"]:
        return _BLACKBOX["estado"]
    codigo = ("import sounddevice as sd; d=sd.query_devices(); a=sd.query_hostapis(); "
              f"print(sum(1 for x in d if {LIVE_DEVICE!r} in x['name'] and 'WASAPI' in a[x['hostapi']]['name']))")
    try:
        r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=15)
        ok = r.stdout.strip() not in ("", "0")
    except Exception:
        ok = False
    _BLACKBOX.update(quando=time.time(), estado={"ok": ok})
    return _BLACKBOX["estado"]


def _erro_legivel(linha):
    from timbrepro.verifica import _erro_abrir
    if "nenhum dispositivo" in linha or "não serve de" in linha:
        return "a Blackbox (USB-Audio) não foi encontrada: confira o cabo USB e rode a verificação"
    return _erro_abrir(linha)


class Live:
    """O `live` da linha de comando num processo à parte; a troca de preset vai pelo stdin."""

    def __init__(self):
        self.proc = None
        self.saida = []
        self.preset = None
        self.gravando = None
        self.erro = None
        self.junto = False
        self.t_junto = None
        self._trava = threading.Lock()

    def ativo(self):
        return self.proc is not None and self.proc.poll() is None

    def iniciar(self, preset, musica="", junto=False, gravar=False, fonte="acomp", acomp_db=-6.0, gate=True, **_):
        """Sempre a Blackbox em WASAPI exclusivo, 44,1 kHz, bloco 256: sem campos para errar."""
        with self._trava:
            if self.ativo():
                raise RuntimeError("o live já está rodando")
            if VERIF.rodando():
                raise RuntimeError("espere a verificação terminar")
            if not blackbox()["ok"]:
                raise RuntimeError("a Blackbox (USB-Audio) não foi encontrada: confira o cabo USB")
            from timbrepro.verifica import encerra_processos, processos_live
            lives = processos_live()
            encerra_processos(lives["esquecidos"])  # de um painel que caiu: só seguram a interface
            if lives["terminal"]:
                raise RuntimeError("tem um live aberto num terminal segurando a Blackbox: aperte Enter nele para fechar")
            self.gravando = None
            self.erro = None
            self.junto = bool(junto)
            self.t_junto = None
            # Sem --gate-db: o live usa o gate que o verifica ajustou a partir do chiado medido.
            cmd = [sys.executable, "-m", "timbrepro", "live", "--preset", str(preset),
                   "--device", LIVE_DEVICE, "--samplerate", str(LIVE_SR), "--block", str(LIVE_BLOCO)]
            cmd += [] if gate else ["--no-gate"]
            latencia_ms = LIVE_LATENCIA_MS
            if gravar or junto:
                pasta = GRAVACOES / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{musica or Path(preset).stem}"
                cmd += ["--grava", str(pasta)]
                self.gravando = str(pasta.resolve())
            if gravar and not junto:
                pasta.mkdir(parents=True, exist_ok=True)
                (pasta / "pedido.json").write_text(json.dumps({"musica": musica, "preset": str(preset)}),
                                                   encoding="utf-8")
            if junto:
                trecho = _audio(musica, "acomp" if fonte == "acomp" else "mix")
                cmd += ["--junto", str(trecho), "--acomp-db", str(float(acomp_db)),
                        "--latencia-ms", str(latencia_ms)]
                pasta.mkdir(parents=True, exist_ok=True)
                (pasta / "pedido.json").write_text(json.dumps({"musica": musica, "fonte": fonte}), encoding="utf-8")
            env = dict(os.environ, TIMBREPRO_WASAPI="exclusivo", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            self.saida = ["$ " + " ".join(cmd[1:])]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1)
            self.preset = str(preset)
            threading.Thread(target=self._ler, args=(self.proc,), daemon=True).start()

    def _ler(self, proc):
        for linha in proc.stdout:
            linha = linha.rstrip().replace("preset> ", "")
            if linha:
                self.saida.append(linha)
                del self.saida[:-200]
                if linha.startswith("Tocar junto:"):
                    self.t_junto = time.time()  # o stream abriu: a contagem começa agora
                if self.junto and linha.startswith("gravação alinhada salva"):
                    threading.Thread(target=self.parar, daemon=True).start()  # trecho acabou: encerra
        codigo = proc.wait()
        if codigo != 0:
            ultima = next((l for l in reversed(self.saida) if l and not l.startswith(" ")), "erro desconhecido")
            self.erro = _erro_legivel(ultima)
        self.saida.append(f"(live encerrado, código {codigo})")

    def trocar(self, preset):
        if not self.ativo():
            raise RuntimeError("o live não está rodando")
        self.proc.stdin.write(f"{preset}\n")
        self.proc.stdin.flush()
        self.preset = str(preset)
        self.saida.append(f"→ preset trocado: {preset}")

    def parar(self):
        if not self.ativo():
            return
        try:
            self.proc.stdin.write("\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.terminate()

    def estado(self):
        ativo = self.ativo()
        gravando = self.gravando if ativo or (self.gravando and Path(self.gravando, "saida.wav").exists()) else None
        pronta = bool(self.gravando and Path(self.gravando, "saida.wav").exists())
        return {"ativo": ativo, "preset": self.preset, "gravando": gravando, "gravacao_pronta": pronta,
                "junto": self.junto, "decorrido_s": time.time() - self.t_junto if ativo and self.t_junto else None,
                "erro": self.erro, "blackbox": blackbox()["ok"], "saida": self.saida[-40:]}


LIVE = Live()


class Verificacao:
    """`python -m timbrepro verifica --json` num processo à parte; a página acompanha os eventos."""

    def __init__(self):
        self.proc = None
        self.eventos = []
        self.saida_ok = None  # resposta da pessoa: ouviu o bipe?
        self.quando = None

    def rodando(self):
        return self.proc is not None and self.proc.poll() is None

    def iniciar(self, liberar=False, bipe=True):
        if self.rodando():
            raise RuntimeError("a verificação já está rodando")
        if LIVE.ativo():
            raise RuntimeError("pare o live antes de verificar: os dois não abrem a Blackbox juntos")
        cmd = [sys.executable, "-m", "timbrepro", "verifica", "--json"]
        cmd += ["--liberar"] if liberar else []
        cmd += [] if bipe else ["--sem-bipe"]
        self.eventos, self.saida_ok, self.quando = [], None if bipe else True, time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._ler, args=(self.proc,), daemon=True).start()

    def _ler(self, proc):
        for linha in proc.stdout:
            linha = linha.strip()
            if not linha:
                continue
            try:
                self.eventos.append(json.loads(linha))
            except json.JSONDecodeError:
                self.eventos.append({"tipo": "log", "texto": linha})
        codigo = proc.wait()
        if not any(e.get("tipo") == "fim" for e in self.eventos):
            erro = next((e["texto"] for e in reversed(self.eventos) if e.get("tipo") == "log"), f"código {codigo}")
            self.eventos.append({"tipo": "fim", "ok": False, "erro": erro})

    def estado(self):
        itens = [e for e in self.eventos if e.get("tipo") == "item"]
        perguntou = any(e.get("tipo") == "pergunta" for e in self.eventos)
        if perguntou and self.saida_ok is not None:
            itens.append({"item": "Saída no fone (bipe)", "ok": bool(self.saida_ok),
                          "medido": "ouvido" if self.saida_ok else "não ouvido",
                          "correcao": "" if self.saida_ok else "confira o fone na saída da Blackbox e o volume de fone dela"})
        fim = next((e for e in self.eventos if e.get("tipo") == "fim"), None)
        fase = next((e for e in reversed(self.eventos) if e.get("tipo") == "fase"), None)
        nivel = next((e for e in reversed(self.eventos) if e.get("tipo") == "nivel"), None)
        pergunta = perguntou and self.saida_ok is None
        aprovado = bool(fim and fim.get("ok") and self.saida_ok)
        return {"rodando": self.rodando(), "itens": itens, "fase": fase and fase["texto"],
                "nivel_db": nivel and nivel["db"], "pergunta": pergunta, "erro": fim and fim.get("erro"),
                "terminou": bool(fim), "aprovado": aprovado, "quando": self.quando}


VERIF = Verificacao()


# ---------------------------------------------------------------- música nova

ETAPAS = ["Arquivo salvo", "Separar a guitarra (Demucs)", "Prever com a CNN do CP3 e do CP2",
          "Limitar o delay", "Gerar prévias e trechos"]
JOBS = {}


def _nome_seguro(nome):
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(nome).stem.lower()).strip("_")
    return base or "musica"


def adicionar(nome_arquivo, dados):
    nome = _nome_seguro(nome_arquivo)
    ext = Path(nome_arquivo).suffix.lower()
    if ext not in EXTENSOES:
        raise ValueError(f"formato {ext} não suportado ({', '.join(EXTENSOES)})")
    pasta = MUSICAS[1]
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / f"{nome}{ext}"
    destino.write_bytes(dados)
    job = {"musica": nome, "etapas": ETAPAS, "feitas": 1, "erro": None, "fim": False, "inicio": time.time(),
           "log": [f"{destino} ({len(dados) / 1e6:.1f} MB)"]}
    JOBS[nome] = job
    threading.Thread(target=_pipeline, args=(destino, job), daemon=True).start()
    return nome


def _pipeline(caminho, job):
    from timbrepro.match import pick_windows, predict_params, separate_guitar, write_preset
    from timbrepro.model import load_predictor
    from timbrepro.saidas import limita_delay

    nome = caminho.stem
    try:
        t = time.time()
        audio = separate_guitar(caminho, SEPARADO)
        job["log"].append(f"stem da guitarra pronto em {time.time() - t:.0f} s")
        job["feitas"] = 2
        janelas = pick_windows(audio)
        chaves = {}
        for conjunto, modelo in MODELOS.items():
            predict, stats = load_predictor(str(modelo))
            params, probs = predict_params(predict, stats, janelas, detalhes=True)
            if not getattr(predict, "legado", True):
                params[PARAM_NAMES.index("drive_level")] = 0.5
            write_preset(params, NOVOS / conjunto / f"{nome}.json", f"{nome} ({conjunto})")
            if conjunto == "cp3":
                chaves = {k: round(v, 3) for k, v in probs.items()}
                write_preset(limita_delay(params), NOVOS / "cp3_delay_limitado" / f"{nome}.json",
                             f"{nome} (cp3, delay limitado)")
        (NOVOS / "chaves").mkdir(parents=True, exist_ok=True)
        (NOVOS / "chaves" / f"{nome}.json").write_text(json.dumps(chaves), encoding="utf-8")
        job["log"].append("chaves do CP3: " + ", ".join(f"{k} {v:.2f}" for k, v in chaves.items()))
        job["feitas"] = 4
        for tipo in ("mix", "guitarra"):
            _audio(nome, tipo)
        for conjunto in CONJUNTOS:
            _audio(nome, "preset", conjunto)
        job["feitas"] = 5
        job["log"].append(f"pronto em {time.time() - job['inicio']:.0f} s")
    except Exception as erro:
        job["erro"] = f"{type(erro).__name__}: {erro}"
        job["log"].append(traceback.format_exc(limit=3))
    job["fim"] = True


# ---------------------------------------------------------------- HTTP

class Painel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        corpo = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def _arquivo(self, caminho, tipo):
        corpo = Path(caminho).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._arquivo(PAGINA, "text/html; charset=utf-8")
            if url.path == "/completo":
                return self._arquivo(PAGINA_COMPLETA, "text/html; charset=utf-8")
            if url.path == "/api/estado":
                return self._json({"musicas": estado_musicas(), "conjuntos": CONJUNTOS,
                                   "parametros": PARAM_NAMES, "live": LIVE.estado(),
                                   "jobs": JOBS, "trecho_s": TRECHO_S})
            if url.path == "/api/live":
                return self._json(dict(LIVE.estado(), verificacao=VERIF.estado()))
            if url.path == "/audio":
                return self._arquivo(_audio(q["musica"], q["tipo"], q.get("conjunto")), "audio/wav")
            if url.path == "/api/onda":
                return self._json(_onda(_audio(q["musica"], q["tipo"], q.get("conjunto"))))
            return self._json({"erro": "não encontrado"}, 404)
        except Exception as erro:
            return self._json({"erro": f"{type(erro).__name__}: {erro}"}, 500)

    def do_POST(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        tamanho = int(self.headers.get("Content-Length", 0))
        corpo = self.rfile.read(tamanho) if tamanho else b""
        try:
            if url.path == "/api/adicionar":
                return self._json({"musica": adicionar(q["nome"], corpo)})
            dados = json.loads(corpo or b"{}")
            if url.path == "/api/live/iniciar":
                musica = dados.pop("musica")
                preset = _preset_path(musica, dados.pop("conjunto"))
                LIVE.iniciar(preset, musica=musica, **dados)
            elif url.path == "/api/live/trocar":
                LIVE.trocar(_preset_path(dados["musica"], dados["conjunto"]))
            elif url.path == "/api/live/parar":
                LIVE.parar()
            elif url.path == "/api/verifica":
                VERIF.iniciar(liberar=bool(dados.get("liberar")), bipe=dados.get("bipe", True))
            elif url.path == "/api/verifica/bipe":
                VERIF.saida_ok = bool(dados.get("ouviu"))
            else:
                return self._json({"erro": "não encontrado"}, 404)
            return self._json(dict(LIVE.estado(), verificacao=VERIF.estado()))
        except Exception as erro:
            return self._json({"erro": f"{erro}"}, 400)


def _preenche_niveis():
    """Calcula aqui, fora do processo do live, o ganho que iguala o volume de cada preset."""
    from timbrepro.live import ganho_do_preset
    for nome in _musicas():
        for conjunto in CONJUNTOS:
            p = _preset_path(nome, conjunto)
            if p:
                try:
                    ganho_do_preset(p, LIVE_SR)
                except Exception:
                    traceback.print_exc()


def servir(porta=8765, abrir=True):
    from timbrepro.verifica import encerra_processos, processos_live

    esquecidos = processos_live()["esquecidos"]
    if esquecidos:  # um painel que caiu deixa o live segurando a Blackbox em modo exclusivo
        encerra_processos(esquecidos)
        print(f"Encerrei {len(esquecidos)} live(s) esquecido(s) que seguravam a interface")
    threading.Thread(target=_preenche_niveis, daemon=True).start()
    servidor = ThreadingHTTPServer(("127.0.0.1", porta), Painel)
    endereco = f"http://localhost:{porta}"
    print(f"Painel do TimbrePro em {endereco} (Ctrl+C para sair)")
    if abrir:
        threading.Timer(1.0, webbrowser.open, args=(endereco,)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        LIVE.parar()
        servidor.server_close()
