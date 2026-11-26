"""Divisão do manifesto em train, val, test_in e test_out, por grupo e nunca no meio de um.

- test_out é fixo: guitarras e guitarristas que o treino nunca vê (Guitar-TECHS P3, IDMT Career SG,
  EGDB). Mede se o modelo generaliza para outro instrumento.
- O resto é dividido dentro de cada estrato (fonte, conteúdo, guitarrista), por grupo, com a meta de
  10% da duração útil em val e 10% em test_in. Estratos com menos de 3 grupos vão todos para o treino.
- A ordem dos grupos vem de um hash de (semente, grupo): a mesma semente dá a mesma divisão, e
  acrescentar uma fonte nova não mexe na partição das antigas.
"""

import hashlib
from collections import defaultdict

PARTITIONS = ("train", "val", "test_in", "test_out")
FRAC_VAL = 0.1
FRAC_TEST = 0.1


def is_test_out(linha):
    return (linha["guitarrista"] == "gt_P3" or linha["guitarra"] == "Career SG"
            or linha["fonte"] == "egdb")


def _ordem(semente, grupo):
    return hashlib.sha1(f"{semente}:{grupo}".encode()).hexdigest()


def assign_splits(linhas, semente=0, frac_val=FRAC_VAL, frac_test=FRAC_TEST):
    """Preenche `particao` em cada linha (in place) e devolve as linhas."""
    estratos = defaultdict(lambda: defaultdict(float))  # estrato -> grupo -> duração útil
    for l in linhas:
        if is_test_out(l):
            l["particao"] = "test_out"
            continue
        estrato = (l["fonte"], l["conteudo"], l["guitarrista"])
        estratos[estrato][l["grupo"]] += float(l["duracao_util_s"] or 0)

    destino = {}
    for grupos in estratos.values():
        ordem = sorted(grupos, key=lambda g: _ordem(semente, g))
        if len(ordem) < 3:
            destino.update({g: "train" for g in ordem})
            continue
        total = sum(grupos.values())
        restantes = list(ordem)
        for particao, frac in (("val", frac_val), ("test_in", frac_test)):
            acumulado = 0.0
            # sempre ao menos 1 grupo, e nunca o último que sobraria para o treino
            while restantes[1:] and (acumulado == 0.0 or acumulado < frac * total):
                g = restantes.pop(0)
                destino[g] = particao
                acumulado += grupos[g] or 1e-9
        destino.update({g: "train" for g in restantes})

    for l in linhas:
        if not is_test_out(l):
            l["particao"] = destino[l["grupo"]]
    return linhas


def resumo(linhas):
    """Minutos úteis por partição e fonte, para conferir a divisão."""
    tabela = defaultdict(float)
    for l in linhas:
        tabela[(l["particao"], l["fonte"])] += float(l["duracao_util_s"] or 0) / 60
    return dict(sorted(tabela.items()))
