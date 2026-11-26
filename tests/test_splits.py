from collections import defaultdict

from timbrepro.splits import assign_splits


def linha(id, fonte="guitar-techs", conteudo="acorde", guitarrista="gt_P1", guitarra="Ibanez PF300",
          grupo=None, util=60.0):
    return {"id": id, "fonte": fonte, "conteudo": conteudo, "guitarrista": guitarrista,
            "guitarra": guitarra, "grupo": grupo or id, "duracao_util_s": str(util), "particao": ""}


def manifesto():
    ls = [linha(f"gt_P1_chords_{i}") for i in range(40)]
    ls += [linha(f"gt_P2_chords_{i}", guitarrista="gt_P2", guitarra="EVH Wolfgang") for i in range(40)]
    ls += [linha(f"gt_P3_music_{i}", conteudo="musica", guitarrista="gt_P3", guitarra="Sire T7")
           for i in range(12)]
    # licks: o mesmo lick em 3 guitarras é um grupo só
    for lick in range(12):
        for g in ("AR", "FS", "LP"):
            ls.append(linha(f"idmt_d2_{g}_Lick{lick}", fonte="idmt", conteudo="lick",
                            guitarrista="idmt_kehling", guitarra=g, grupo=f"idmt_d2_lick{lick}"))
    ls += [linha(f"idmt_d4_careersg_{i}", fonte="idmt", conteudo="musica", guitarrista="idmt_d4",
                 guitarra="Career SG") for i in range(10)]
    ls += [linha("gt_P1_singlenotes", conteudo="nota", util=550.0)]
    return ls


def test_nenhum_grupo_em_duas_particoes():
    por_grupo = defaultdict(set)
    for l in assign_splits(manifesto()):
        por_grupo[l["grupo"]].add(l["particao"])
    assert all(len(p) == 1 for p in por_grupo.values())


def test_test_out_fixo():
    ls = assign_splits(manifesto())
    for l in ls:
        fixo = l["guitarrista"] == "gt_P3" or l["guitarra"] == "Career SG"
        assert (l["particao"] == "test_out") == fixo


def test_mesma_semente_mesma_divisao_e_outra_semente_muda():
    a = [l["particao"] for l in assign_splits(manifesto(), semente=0)]
    b = [l["particao"] for l in assign_splits(manifesto(), semente=0)]
    c = [l["particao"] for l in assign_splits(manifesto(), semente=1)]
    assert a == b and a != c


def test_fracoes_de_val_e_test_in_por_estrato():
    ls = [l for l in assign_splits(manifesto()) if l["guitarrista"] == "gt_P1" and l["conteudo"] == "acorde"]
    for particao in ("val", "test_in"):
        frac = sum(l["particao"] == particao for l in ls) / len(ls)
        assert 0.07 <= frac <= 0.13


def test_estrato_com_poucos_grupos_vai_todo_para_o_treino():
    ls = assign_splits(manifesto())
    notas = next(l for l in ls if l["id"] == "gt_P1_singlenotes")
    assert notas["particao"] == "train"


def test_todas_as_particoes_aparecem():
    assert {l["particao"] for l in assign_splits(manifesto())} == {"train", "val", "test_in", "test_out"}
