"""Margens pareadas entre modelos nos oito protocolos. Uso: python -B ranking.py /caminho/poc2."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import json

from camadas import jsonl, save


def main(proj):
    """Run this module's documented analysis using the provided experiment root."""
    d = proj / "data/rodada_v1"
    original = json.loads((d / "analise/resultados.json").read_text())
    models = original["modelos"]
    facets = list(original["facetas"])
    cases = {r["case_id"]:r["patologia"] for r in jsonl(proj / "data/corpus/corpus_v1_achados.jsonl")}
    idx = {case:i for i, case in enumerate(cases)}
    versions = ["O", "AO"]
    judges = [{(r["dx"], r["label"]):r["veredito"]=="y"
               for r in jsonl(d / f"juiz/cache_{name}.jsonl")} for name in facets]
    hit = np.full((len(versions),len(facets),len(models),len(cases),3), -1, dtype=np.int8)
    for src in ("A", "B"):
        for row in jsonl(d / f"respostas_{src}.jsonl"):
            if row["versao"] not in versions:
                continue
            v, m, c, s = (versions.index(row["versao"]), models.index(row["nome"]),
                          idx[row["case_id"]], row["rep"]-1)
            dx = [x.strip() for x in (row["diagnosticos"] or [])[:5]]
            assert hit[v,0,m,c,s] == -1
            hit[v,:,m,c,s] = [any(j[x,cases[row["case_id"]]] for x in dx) for j in judges]
    assert (hit >= 0).all()
    scores = hit.mean(axis=-1)
    contrasts, labels = [], []
    for v, version in enumerate(versions):
        for f, facet in enumerate(facets):
            for m, model in enumerate(models):
                assert np.isclose(scores[v,f,m].mean(), original["facetas"][facet]["acerto"][model][version])
            for a,b in combinations(range(len(models)),2):
                contrasts.append(scores[v,f,a]-scores[v,f,b])
                labels.append((version,facet,models[a],models[b]))
    matrix = np.column_stack(contrasts)
    rng = np.random.default_rng(2611)
    weights = np.zeros((10000,len(cases)),dtype=np.float32)
    pats = np.array(list(cases.values()))
    for pat in np.unique(pats):
        ix = np.flatnonzero(pats==pat)
        weights[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(weights))
    boot = weights @ matrix / len(cases)
    point = matrix.mean(axis=0)
    sd = boot.std(axis=0,ddof=1)
    active = sd > 1e-12
    factor = np.quantile(np.max(abs((boot[:,active]-point[active])/sd[active]),axis=1),.95)
    rows = [dict(versao=v,juiz=j,modelo_a=a,modelo_b=b,delta_pp=100*p,
                 ic95_simult_inf=100*(p-factor*s),ic95_simult_sup=100*(p+factor*s))
            for (v,j,a,b),p,s in zip(labels,point,sd)]
    output = Path(__file__).resolve().parent
    save(output / "ranking_pareado.csv",rows)
    summary = []
    for a,b in dict.fromkeys((a,b) for _,_,a,b in labels):
        r=[r for r in rows if (r["modelo_a"],r["modelo_b"])==(a,b)]
        summary.append(dict(modelo_a=a,modelo_b=b,
                            a_frente=sum(x["delta_pp"]>0 for x in r),
                            b_frente=sum(x["delta_pp"]<0 for x in r),
                            min_pp=min(x["delta_pp"] for x in r),max_pp=max(x["delta_pp"] for x in r),
                            min_inf=min(x["ic95_simult_inf"] for x in r),max_sup=max(x["ic95_simult_sup"] for x in r)))
    save(output / "ranking_resumo.csv",summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
