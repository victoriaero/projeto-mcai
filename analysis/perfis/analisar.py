"""Perfis por posição, composição do corpus e discordâncias entre métricas.

Uso: python -B analisar.py /caminho/poc2
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def salvar(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def limites(boot):
    return np.quantile(boot, (0.025, 0.975), axis=0)


def carregar(proj):
    """Load model weights or cached experimental tensors for the requested analysis."""
    sys.path.insert(0, str(proj / "scripts"))
    import hdf1_rodada_v1 as hdf
    from julgar import ler_vereditos

    d = proj / "data/rodada_v1"
    origem = json.loads((d / "analise/resultados.json").read_text())
    modelos = origem["modelos"]
    casos = list(jsonl(proj / "data/corpus/corpus_v1_achados.jsonl"))
    ids = {r["case_id"]: i for i, r in enumerate(casos)}
    juizes = [("olmo_hddx", "olmo-3.1:32b-instruct"),
              ("mistral_hddx", "mistral-small:22b")]
    vereditos = [ler_vereditos(d / f"juiz/cache_{nome}.jsonl", tag) for nome, tag in juizes]
    arv = hdf.H.Arvore()
    assert hdf.H.cmd_testes(arv, saida=lambda _: None)[0]
    ref, _ = hdf.referencias(casos, hdf.gabaritos(arv)[0])
    ref = {k: hdf.H.aumentar(arv, cods) for k, cods in ref.items()}
    codigos = {r["texto"]: r["codigo"] for r in jsonl(d / "hdf1/mapeamento_olmo.jsonl")}

    versoes = ["O", "M", "AO"]
    shape = (len(modelos), len(versoes), len(casos), 3)
    rank = np.zeros((*shape, len(juizes)), dtype=np.int8)
    hierarchy = np.full(shape, np.nan)
    for name in ("A", "B"):
        for r in jsonl(d / f"respostas_{name}.jsonl"):
            if r["versao"] not in versoes:
                continue
            k = (modelos.index(r["nome"]), versoes.index(r["versao"]), ids[r["case_id"]], r["rep"]-1)
            assert np.isnan(hierarchy[k])
            dx = [x.strip() for x in (r["diagnosticos"] or [])[:5]]
            gold = casos[k[2]]["patologia"]
            for j, ver in enumerate(vereditos):
                rank[k + (j,)] = next((i for i, x in enumerate(dx, 1) if ver[x, gold] == "y"), 6)
            cods = [codigos[x] for x in dx if codigos.get(x)]
            hierarchy[k] = hdf.H.prf(ref[r["case_id"]], hdf.H.aumentar(arv, cods))[2]
    assert np.isfinite(hierarchy).all() and (rank > 0).all()
    for m, modelo in enumerate(modelos):
        for v, versao in enumerate(versoes):
            for j, (juiz, _) in enumerate(juizes):
                assert np.isclose((rank[m, v, :, :, j] <= 5).mean(), origem["facetas"][juiz]["acerto"][modelo][versao])
    report = json.loads((d / "hdf1/analise_parcial_olmo/resultados.json").read_text())
    for m, modelo in enumerate(modelos):
        for v, contraste in ((1, "M − O"), (2, "AO − O")):
            esperado = report["olmo_cru"]["contrastes"][f"{modelo}|{contraste}"]["media"]
            assert np.isclose((hierarchy[m, v] - hierarchy[m, 0]).mean(), esperado)
    return modelos, versoes, [nome for nome, _ in juizes], casos, rank, hierarchy


def main(proj):
    """Run this module's documented analysis using the provided experiment root."""
    modelos, versoes, juizes, casos, ranks, hf = carregar(proj)
    pathology = np.array([row["patologia"] for row in casos])
    diseases = np.unique(pathology)
    groups = [np.flatnonzero(pathology == p) for p in diseases]
    rng = np.random.default_rng(2611)
    B = 10000
    weights = np.zeros((B, len(casos)), dtype=np.float32)
    for g in groups:
        weights[:, g] = rng.multinomial(len(g), np.full(len(g), 1/len(g)), size=B)
    equal = np.zeros(len(casos))
    for g in groups:
        equal[g] = 1 / (len(g) * len(groups))
    weight_micro = weights / len(casos)
    weight_macro = weights * equal

    curve, rank_partition, balance, composition, divergence, gaps = [], [], [], [], [], []
    for m, modelo in enumerate(modelos):
        for v, versao in enumerate(versoes[1:], 1):
            for j, juiz in enumerate(juizes):
                initial = ranks[m, 0, :, :, j]
                altered = ranks[m, v, :, :, j]
                base = (initial[:, :, None] <= np.arange(1, 6)).mean(axis=1)
                target = (altered[:, :, None] <= np.arange(1, 6)).mean(axis=1)
                d = target - base
                blo, bhi = limites(weight_micro @ d)
                for ix, k in enumerate(range(1, 6)):
                    curve.append(dict(modelo=modelo, versao=versao, juiz=juiz, k=k,
                                      perguntas_pct=100*base[:, ix].mean(), alternativo_pct=100*target[:, ix].mean(),
                                      delta_pp=100*d[:, ix].mean(), inf=100*blo[ix], sup=100*bhi[ix]))
                gap = d[:, 0] - d[:, 4]
                low, high = 100 * limites(weight_micro @ gap)
                gaps.append(dict(modelo=modelo, versao=versao, juiz=juiz,
                                 efeito_top1_menos_top5_pp=100*gap.mean(), ic95_inf=low, ic95_sup=high))
                both = (initial <= 5) & (altered <= 5)
                rank_partition.append(dict(
                    modelo=modelo, versao=versao, juiz=juiz, pares=initial.size,
                    ausente_nos_dois=int(((initial == 6) & (altered == 6)).sum()),
                    entrou=int(((initial == 6) & (altered <= 5)).sum()),
                    saiu=int(((initial <= 5) & (altered == 6)).sum()),
                    conservou_e_subiu=int((both & (altered < initial)).sum()),
                    conservou_e_desceu=int((both & (altered > initial)).sum()),
                    mesma_posicao=int((both & (altered == initial)).sum()),
                ))
                d5 = d[:, 4]
                estimativas = (d5.mean(), equal @ d5)
                micros = weight_micro @ d5
                macros = weight_macro @ d5
                lmic, hmic = 100 * limites(micros)
                lmac, hmac = 100 * limites(macros)
                ldiff, hdiff = 100 * limites(macros - micros)
                balance.append(dict(modelo=modelo, versao=versao, juiz=juiz,
                                    casos=len(casos), patologias=len(diseases),
                                    delta_amostra_pp=100*estimativas[0], amostra_ic_inf=lmic, amostra_ic_sup=hmic,
                                    delta_patologias_iguais_pp=100*estimativas[1], iguais_ic_inf=lmac, iguais_ic_sup=hmac,
                                    iguais_menos_amostra_pp=100*(estimativas[1]-estimativas[0]),
                                    diferenca_ic_inf=ldiff, diferenca_ic_sup=hdiff))
                for p, g in zip(diseases, groups):
                    n = len(g)
                    subtotal = d5[g].sum()
                    composition.append(dict(modelo=modelo, versao=versao, juiz=juiz, patologia=p, casos=n,
                                            delta_pp=100*subtotal/n, contribuicao_pp=100*subtotal/len(casos),
                                            delta_sem_essa_doenca_pp=100*(d5.sum()-subtotal)/(len(casos)-n)))

            dj = (ranks[m, v, :, :, 0] <= 5).astype(int) - (ranks[m, 0, :, :, 0] <= 5)
            dh = hf[m, v] - hf[m, 0]
            for top, estado in ((-1, "perdeu"), (0, "igual"), (1, "ganhou")):
                select = dj == top
                n = int(select.sum())
                for threshold in (0.025, 0.05, 0.10):
                    down = int((select & (dh <= -threshold)).sum())
                    up = int((select & (dh >= threshold)).sum())
                    divergence.append(dict(
                        modelo=modelo, versao=versao, transicao_top5=estado, limiar_f1=threshold,
                        pares=n, f1_caiu=down, f1_subiu=up, f1_varia_menos_do_limiar=n-down-up,
                        delta_f1_medio=float(dh[select].mean()) if n else "",
                    ))

    out = Path(__file__).resolve().parent
    for filename, rows in [
        ("curva_topk.csv", curve), ("contraste_top1_top5.csv", gaps),
        ("transicoes_posicao.csv", rank_partition),
        ("ponderacao.csv", balance), ("contribuicao_patologia.csv", composition),
        ("top5_vs_f1_hierarquico.csv", divergence),
    ]:
        salvar(out / filename, rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
