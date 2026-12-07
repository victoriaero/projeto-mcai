import sys
"""Audita as discordâncias dos juízes em dois grupos graves da rodada."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

P = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent
ROTULOS = ("Possible NSTEMI / STEMI", "Acute pulmonary edema")
FACETAS = ("olmo_hddx", "mistral_hddx", "olmo_criterio", "mistral_criterio")


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def ler_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gravar(nome, rows):
    with (OUT / nome).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


corpus = {r["case_id"]:r["patologia"] for r in jsonl(P / "data/corpus/corpus_v1_achados.jsonl")}
caches = {}
for facet in FACETAS:
    entries = list(jsonl(P / f"data/rodada_v1/juiz/cache_{facet}.jsonl"))
    assert all(r["parser"] == "v2" for r in entries)
    caches[facet] = {(r["dx"], r["label"]): r["veredito"].lower() for r in entries}
medicas = {}
for name, filename in (("bia", "validacao_juiz_bia_2026-11-21.csv"),
                       ("carol", "validacao_juiz_carol_2026-11-22.csv")):
    annotation_path = P / "data/anotacao_humana/respostas" / filename
    # Private pilot annotations are optional and are not part of this release.
    if not annotation_path.exists():
        continue
    for r in ler_csv(annotation_path):
        key = (r["diagnostico_previsto"].strip().casefold(), r["diagnostico_correto"].strip().casefold())
        medicas.setdefault(key, {})[name] = r["avaliacao (y/a/n/?)"].strip().lower()

respostas = {}
pares = defaultdict(Counter)
exemplos = defaultdict(list)
for origem in ("A", "B"):
    for r in jsonl(P / f"data/rodada_v1/respostas_{origem}.jsonl"):
        if r["nome"] != "MedGemma-27B" or r["versao"] not in ("O", "AO"):
            continue
        label = corpus[r["case_id"]]
        if label not in ROTULOS:
            continue
        key = (r["case_id"], r["rep"], r["versao"])
        assert key not in respostas
        dx = [x.strip() for x in (r["diagnosticos"] or [])[:5]]
        respostas[key] = dx
        for rank, d in enumerate(dx, 1):
            assert all((d, label) in caches[f] for f in FACETAS)
            vals = tuple(caches[f][d, label] for f in FACETAS)
            cont = pares[label, d, vals]
            cont["ocorrencias_"+r["versao"]] += 1
            cont["posicao_1"] += rank == 1
            if len(exemplos[label, d, vals]) < 3:
                exemplos[label, d, vals].append(f'{r["case_id"]}/{r["rep"]}/{r["versao"]}/{rank}')
assert len(respostas) == 31*3*2

stats = defaultdict(Counter)
decisivos = Counter()
casos = []
for case, rep in sorted({(c,r) for c,r,v in respostas}):
    label = corpus[case]
    lists = [respostas[case,rep,v] for v in ("O","AO")]
    hits = [[any(caches[f][d,label] == "y" for d in dx) for dx in lists] for f in FACETAS]
    stats[label]["pares"] += 1
    for i, f in enumerate(FACETAS):
        stats[label][f+"_entrada"] += not hits[i][0] and hits[i][1]
        stats[label][f+"_saida"] += hits[i][0] and not hits[i][1]
    dif = [int(h[1])-int(h[0]) for h in hits]
    stats[label]["efeito_difere_olmo_mistral"] += dif[0] != dif[1]
    details = []
    for v, dx in zip(("O","AO"), lists):
        flagged = []
        for d in dx:
            a, b = (caches[f][d,label] == "y" for f in FACETAS[:2])
            if a == b:
                continue
            # A discordância determina a pontuação de uma configuração quando
            # a outra não reconhece nenhum diagnóstico na mesma resposta.
            affects = (a and not hits[1][("O","AO").index(v)]) or (b and not hits[0][("O","AO").index(v)])
            if affects:
                decisivos[label,d,v,"olmo" if a else "mistral"] += 1
                flagged.append(d)
        details.append(flagged)
    casos.append(dict(case_id=case, repeticao=rep, diagnostico_correto=label,
                      lista_O=json.dumps(lists[0],ensure_ascii=False),
                      lista_AO=json.dumps(lists[1],ensure_ascii=False),
                      olmo_O=int(hits[0][0]),olmo_AO=int(hits[0][1]),
                      mistral_O=int(hits[1][0]),mistral_AO=int(hits[1][1]),
                      olmo_criterio_O=int(hits[2][0]),olmo_criterio_AO=int(hits[2][1]),
                      mistral_criterio_O=int(hits[3][0]),mistral_criterio_AO=int(hits[3][1]),
                      efeito_olmo=dif[0],efeito_mistral=dif[1],
                      discordancias_decisivas_O=json.dumps(details[0],ensure_ascii=False),
                      discordancias_decisivas_AO=json.dumps(details[1],ensure_ascii=False)))
assert stats[ROTULOS[0]]["olmo_hddx_entrada"] == 21
assert stats[ROTULOS[0]]["mistral_hddx_saida"] == 9
assert stats[ROTULOS[1]]["mistral_hddx_saida"] == 15

rows = []
for (label,d,vals), c in sorted(pares.items(),key=lambda x: -(x[1]["ocorrencias_O"]+x[1]["ocorrencias_AO"])):
    ann = medicas.get((d.casefold(),label.casefold()),{})
    rows.append(dict(diagnostico_correto=label,diagnostico_previsto=d,
                     olmo_hddx=vals[0],mistral_hddx=vals[1],olmo_criterio=vals[2],mistral_criterio=vals[3],
                     ocorrencias_O=c["ocorrencias_O"],ocorrencias_AO=c["ocorrencias_AO"],posicao_1=c["posicao_1"],
                     decisivo_olmo_O=decisivos[label,d,"O","olmo"],decisivo_olmo_AO=decisivos[label,d,"AO","olmo"],
                     decisivo_mistral_O=decisivos[label,d,"O","mistral"],decisivo_mistral_AO=decisivos[label,d,"AO","mistral"],
                     anotacao_bia=ann.get("bia",""),anotacao_carol=ann.get("carol",""),
                     exemplos="; ".join(exemplos[label,d,vals])))
gravar("diagnosticos.csv",rows)
gravar("respostas_pareadas.csv",casos)
gravar("resumo.csv",[dict(diagnostico_correto=label, **dict(stats[label])) for label in ROTULOS])
