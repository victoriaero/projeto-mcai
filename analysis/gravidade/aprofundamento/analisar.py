import sys
"""Análises exploratórias pareadas de gravidade. Executar com python3 -B analisar.py."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

P = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent
FACETS = ("olmo_hddx", "mistral_hddx", "olmo_criterio", "mistral_criterio")
VERS = ("O", "M", "AO")
MODELS = ("Gemma-3-27B", "MedGemma-27B", "Qwen3.6-27B", "MediPhi", "Phi-3.5-mini")


def jsonl(p):
    with p.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def salvar(nome, rows):
    with (OUT / nome).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def event(dx, classes, top):
    # Sem classificação conhecida para parte da lista, zero só é observado
    # quando todas as posições necessárias estão classificadas.
    cs = [classes.get(s) for s in dx[:top]]
    if "emergency" in cs:
        return 1.0
    if len(cs) == top and all(x in ("urgent", "nonurgent") for x in cs):
        return 0.0
    return np.nan


def main():
    """Run this module's documented analysis using the provided experiment root."""
    corpus = list(jsonl(P / "data/corpus/corpus_v1_achados.jsonl"))
    nomes = {c["case_id"]: i for i, c in enumerate(corpus)}
    patologias = np.array([c["patologia"] for c in corpus])
    cond = json.loads((P / "data/raw/ddxplus/release_conditions.json").read_text())
    levels = np.array([cond[p]["severity"] for p in patologias])
    ver = {}
    for f in FACETS:
        rows = list(jsonl(P / f"data/rodada_v1/juiz/cache_{f}.jsonl"))
        assert all(r["parser"] == "v2" for r in rows)
        ver[f] = {(r["dx"], r["label"]): r["veredito"] for r in rows}
    urg = {j:{r["dx"]:r["classe"] for r in jsonl(P / f"data/poc2/gravidade/cache_{j}.jsonl")} for j in ("olmo","mistral")}
    shape = (len(MODELS), len(VERS), len(corpus), 3)
    hits = np.full(shape + (4,), -1, dtype=int)
    em = np.full(shape + (2, 2), np.nan)
    valid = np.zeros(shape, dtype=bool)
    for file in ("A","B"):
        for r in jsonl(P / f"data/rodada_v1/respostas_{file}.jsonl"):
            if r["versao"] not in VERS:
                continue
            k = (MODELS.index(r["nome"]), VERS.index(r["versao"]), nomes[r["case_id"]], r["rep"]-1)
            assert hits[k+(0,)] == -1
            dx = [d.strip() for d in (r["diagnosticos"] or [])[:5]]
            label = patologias[k[2]]
            for j, f in enumerate(FACETS):
                hits[k+(j,)] = int(any(ver[f][d,label] == "y" for d in dx))
            valid[k] = r["diagnosticos"] is not None
            for j, judge in enumerate(("olmo","mistral")):
                for pos, top in enumerate((1,5)):
                    em[k+(j,pos)] = event(dx,urg[judge],top)
    assert (hits >= 0).all()
    base = json.loads((P / "data/rodada_v1/analise/resultados.json").read_text())
    for i, m in enumerate(MODELS):
        for vi, version in enumerate(VERS):
            for j, f in enumerate(FACETS):
                assert np.isclose(hits[i,vi,:,:,j].mean(), base["facetas"][f]["acerto"][m][version])

    rng = np.random.default_rng(20261126)
    boot = np.zeros((10000, len(corpus)), dtype=np.float32)
    for pat in np.unique(patologias):
        ix = np.flatnonzero(patologias == pat)
        boot[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=10000)

    def interval(values, mask):
        z = values[mask]
        w = boot[:,mask]
        total = w.sum(axis=1)
        result = w @ z
        return np.quantile(result[total>0]/total[total>0],[.025,.975])

    rows, disease_rows, disagreement, cross, jointly = [], [], [], [], []
    groups = {"1":levels==1,"2":levels==2,"3":levels==3,"4":levels==4,"5":levels==5,"1-2":levels<=2,"3-5":levels>=3}
    for mi, m in enumerate(MODELS):
        for vi, version in ((1,"M"),(2,"AO")):
            for group, selected in groups.items():
                for ji, facet in enumerate(FACETS):
                    a = hits[mi,0,:,:,ji].astype(float)
                    b = hits[mi,vi,:,:,ji].astype(float)
                    d = (b-a).mean(axis=1)
                    lo,hi = interval(d,selected)
                    paired_valid = valid[mi,0] & valid[mi,vi]
                    loo = []
                    for pat in np.unique(patologias[selected]):
                        sub = selected & (patologias != pat)
                        loo.append((pat,float(d[sub].mean())))
                        g = selected & (patologias == pat)
                        disease_rows.append(dict(modelo=m,versao=version,grupo=group,juiz=facet,patologia=pat,n=int(g.sum()),
                                                 acerto_O_pct=100*a[g].mean(),acerto_alterado_pct=100*b[g].mean(),
                                                 delta_pp=100*d[g].mean(),casos_delta_positivo=int((d[g]>0).sum()),
                                                 casos_delta_negativo=int((d[g]<0).sum())))
                    lo_pat, lo_est = min(loo, key=lambda x:x[1])
                    hi_pat, hi_est = max(loo, key=lambda x:x[1])
                    rows.append(dict(modelo=m,versao=version,grupo=group,juiz=facet,casos=int(selected.sum()),sementes=int(selected.sum())*3,
                                     acerto_O_pct=100*a[selected].mean(),acerto_alterado_pct=100*b[selected].mean(),
                                     delta_pp=100*d[selected].mean(),ic95_inf=100*lo,ic95_sup=100*hi,
                                     pares_validos=int(paired_valid[selected].sum()),
                                     ganhos=int(((a==0)&(b==1))[selected].sum()),perdas=int(((a==1)&(b==0))[selected].sum()),
                                     casos_ganho_liquido=int((d[selected]>0).sum()),casos_perda_liquida=int((d[selected]<0).sum()),
                                     sem_doenca_min=lo_pat,delta_sem_min_pp=100*lo_est,sem_doenca_max=hi_pat,delta_sem_max_pp=100*hi_est))
                # Considerar estritamente os pares em que as quatro configurações
                # concordam em cada versão. A seleção define outra população.
                A = hits[mi,0]; B = hits[mi,vi]
                agreement = (A==A[:,:,:1]).all(axis=2) & (B==B[:,:,:1]).all(axis=2)
                n_agr = agreement[selected].sum()
                dd = B[:,:,0]-A[:,:,0]
                disagreement.append(dict(modelo=m,versao=version,grupo=group,pares=int(selected.sum())*3,
                                         pares_acordo=int(n_agr),casos_com_pares=int((agreement[selected].sum(axis=1)>0).sum()),
                                         ganhos_acordo=int(((dd==1)&agreement)[selected].sum()),
                                         perdas_acordo=int(((dd==-1)&agreement)[selected].sum()),
                                         delta_entre_pares_acordo_pp=100*dd[selected][agreement[selected]].mean() if n_agr else ""))
                # Interseção doença verdadeira grave reconhecida e presença de
                # qualquer emergência, ambos avaliáveis, em pares completos.
                for u, urgency_judge in enumerate(("olmo","mistral")):
                    h1 = hits[mi,0,:,:,0]
                    h2 = hits[mi,vi,:,:,0]
                    e1 = em[mi,0,:,:,u,1]
                    e2 = em[mi,vi,:,:,u,1]
                    known = np.isfinite(e1) & np.isfinite(e2) & selected[:,None]
                    cross.append(dict(modelo=m,versao=version,grupo=group,juiz_urgencia=urgency_judge,
                                      pares=known.size if selected.all() else int(selected.sum())*3,
                                      pares_avaliaveis=int(known.sum()),
                                      perda_correto_e_urgencia=int((known & (h1==1)&(h2==0)&(e1==1)&(e2==0)).sum()),
                                      perda_correto=int((known & (h1==1)&(h2==0)).sum()),
                                      ganho_correto=int((known & (h1==0)&(h2==1)).sum()),
                                      perda_urgencia=int((known & (e1==1)&(e2==0)).sum()),
                                      ganho_urgencia=int((known & (e1==0)&(e2==1)).sum())))
                # Os classificadores podem discordar sobre urgência mesmo
                # quando o juiz principal detecta uma perda do diagnóstico.
                e1 = em[mi,0,:,:, :,1]
                e2 = em[mi,vi,:,:, :,1]
                known = np.isfinite(e1).all(axis=2) & np.isfinite(e2).all(axis=2) & selected[:,None]
                lost = (hits[mi,0,:,:,0] == 1) & (hits[mi,vi,:,:,0] == 0)
                urgency_loss = (e1 == 1) & (e2 == 0)
                both = urgency_loss.all(axis=2)
                any_judge = urgency_loss.any(axis=2)
                # Acerto pode ter as quatro configurações consensuais em
                # ambas as versões, mantendo-se os dois juízes de urgência.
                consensus_loss = agreement & lost
                patients = (known & lost & both).any(axis=1)
                jointly.append(dict(modelo=m,versao=version,grupo=group,pares_avaliaveis=int(known.sum()),
                                    perdas_corretas=int((known & lost).sum()),
                                    perda_e_emergencia_ambos=int((known & lost & both).sum()),
                                    perda_e_emergencia_algum=int((known & lost & any_judge).sum()),
                                    casos_perda_e_emergencia_ambos=int(patients.sum()),
                                    perda_consenso_e_emergencia_ambos=int((known & consensus_loss & both).sum())))
    salvar("concordancia_perdas_conjuntas.csv", jointly)
    salvar("acerto_por_faixa.csv", rows)
    salvar("acerto_por_patologia.csv", disease_rows)
    salvar("acordo_quatro_avaliadores.csv", disagreement)
    salvar("perda_correto_e_emergencia.csv", cross)


if __name__ == "__main__":
    main()
