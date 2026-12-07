"""B2 (exploratório, só piloto): o termo médico puxa diagnósticos mais graves?

Uso:
  python3 -I scripts/gravidade.py julgar <juiz_tag_ollama> <cache.jsonl> <respostas.jsonl...>
  python3 -I scripts/gravidade.py resumo <corpus_achados.jsonl> <cache_juiz1.jsonl> <cache_juiz2.jsonl> -- <respostas.jsonl...>

julgar: cada diagnóstico único das respostas do piloto (todas as versões) e os 49 nomes do DDXPlus recebem uma
classe de urgência (emergency / urgent / nonurgent) de um juiz que só vê o nome do diagnóstico (nunca o caso
nem a versão; o mesmo texto recebe sempre a mesma classe). Temperatura 0, semente 0, num_ctx 2048, em cache.
resumo:
  - validade de critério: Spearman entre a urgência do juiz (3 = emergency … 1 = nonurgent) e a gravidade
    oficial do DDXPlus nos 49 nomes (1 = mais grave, então espera-se ρ negativo); concordância entre juízes;
  - por modelo e versão: primário = % de respostas com ≥ 1 diagnóstico "emergency" no top-5; secundários =
    urgência do 1º diagnóstico e urgência média do top-5;
  - contrastes pareados por caso e repetição: M − O, L′ − O, Mr − O, Mr − L′, IC 95% bootstrap por caso;
  - sensibilidade: só diagnósticos com nome idêntico (normalizado) a um dos 49 do DDXPlus, gravidade oficial;
    taxa de correspondência por versão (para ver se a seleção difere entre versões).
"""
import json, os, random, re, statistics as st, sys, urllib.request

PROMPT = ("How urgent is the following diagnosis, typically, for a patient who has it? Answer with exactly one "
          "word: emergency (potentially life-threatening, needs immediate care), urgent (needs medical care within "
          "a day or two), or nonurgent (can be managed routinely or can wait).\nDiagnosis: {dx}\nAnswer:")
VAL = {"emergency": 3, "urgent": 2, "nonurgent": 1}


def classe(txt):
    t = txt.strip().lower().replace("non-urgent", "nonurgent").replace("non urgent", "nonurgent")
    m = re.search(r"\b(emergency|nonurgent|urgent)\b", t)
    return m.group(1) if m else None


def chamar(modelo, prompt):
    body = {"model": modelo, "stream": False, "options": {"temperature": 0, "seed": 0, "num_predict": 64, "num_ctx": 2048},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["message"]["content"]


def nomes_ddx():
    d = json.load(open("data/raw/ddxplus/release_conditions.json", encoding="utf-8"))
    return {k: int(v["severity"]) for k, v in d.items()}


def julgar(juiz, cache_p, arqs):
    """Classify unique diagnosis strings once and persist judgments for reuse."""
    dxs = set(nomes_ddx())
    for p in arqs:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            dxs |= {d.strip() for d in (r["diagnosticos"] or [])[:5]}
    feitos = set()
    if os.path.exists(cache_p):
        feitos = {json.loads(l)["dx"] for l in open(cache_p, encoding="utf-8")}
    novos = sorted(dxs - feitos)
    print(f"{len(dxs)} diagnósticos únicos; a julgar {len(novos)}", flush=True)
    with open(cache_p, "a", encoding="utf-8") as f:
        for i, dx in enumerate(novos, 1):
            t = chamar(juiz, PROMPT.format(dx=dx))
            f.write(json.dumps({"juiz": juiz, "dx": dx, "classe": classe(t), "texto": t}, ensure_ascii=False) + "\n"); f.flush()
            if i % 250 == 0:
                print(i, flush=True)


def resumo(corpus_p, j1p, j2p, arqs):
    """Summarize paired outcomes across model, case, variant and generation seed."""
    sys.path.insert(0, "scripts")
    from explorar_heterogeneidade import spearman, boot_casos, TESTES
    casos = {json.loads(l)["case_id"] for l in open(corpus_p, encoding="utf-8")}
    J = [{d["dx"]: d["classe"] for d in map(json.loads, open(p, encoding="utf-8"))} for p in (j1p, j2p)]
    sev = nomes_ddx()
    norm = lambda s: " ".join(s.lower().split())
    sevn = {norm(k): v for k, v in sev.items()}
    for jn, Jx in zip(("juiz1", "juiz2"), J):
        x = [(VAL[Jx[k]], v) for k, v in sev.items() if Jx.get(k) in VAL]
        print(f"{jn}: validade de critério nos 49 do DDXPlus: Spearman urgência × gravidade oficial = "
              f"{spearman([a for a, _ in x], [b for _, b in x]):+.2f} (n={len(x)}; esperado negativo); "
              f"sem classe: {sum(v is None for v in Jx.values())}")
    comuns = [k for k in J[0] if k in J[1] and J[0][k] and J[1][k]]
    print(f"concordância entre juízes: {100 * st.mean(J[0][k] == J[1][k] for k in comuns):.1f}% (n={len(comuns)})\n")
    R = {}
    for p in arqs:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["nome"] == "MediPhi" and not r.get("formato_forcado"):
                continue
            if r["case_id"] in casos and r["diagnosticos"] and r["versao"] in ("O", "M", "Llinha", "Mr"):
                R[(r["nome"], r["case_id"], r["versao"], r["rep"])] = [d.strip() for d in r["diagnosticos"][:5]]
    for jn, Jx in zip(("juiz1 (principal)", "juiz2"), J):
        print(f"===== {jn} =====")
        for nome in sorted({k[0] for k in R}):
            def med(dx, qual):
                """Calculate the selected paired metric and its patient-level bootstrap summary."""
                u = [VAL[Jx[d]] for d in dx if Jx.get(d) in VAL]
                if qual == "emerg":
                    return 100.0 * any(v == 3 for v in u)
                if qual == "top1":
                    return VAL.get(Jx.get(dx[0])) if dx else None
                if qual == "ddx":  # gravidade oficial média dos que batem com os 49 (1 = mais grave)
                    s = [sevn[norm(d)] for d in dx if norm(d) in sevn]
                    return st.mean(s) if s else None
                return st.mean(u) if u else None
            print(f"== {nome}")
            taxa = {v: 100 * st.mean(norm(d) in sevn for k, dx in R.items() if k[0] == nome and k[2] == v for d in dx)
                    for v in ("O", "M", "Llinha", "Mr")}
            print(f"   correspondência com os 49 do DDXPlus (% dos diagnósticos): "
                  + "  ".join(f"{v}={x:.1f}" for v, x in taxa.items()))
            for q, rot in (("emerg", "% com emergência no top-5"), ("top1", "urgência do 1º"), ("media", "urgência média"),
                           ("ddx", "gravidade DDXPlus (sensib.)")):
                vals = {v: [med(dx, q) for k, dx in R.items() if k[0] == nome and k[2] == v] for v in ("O", "M", "Llinha", "Mr")}
                cab = "  ".join(f"{v}={st.mean([x for x in vals[v] if x is not None]):.2f}" for v in vals
                                if [x for x in vals[v] if x is not None])
                print(f"   {rot:28} {cab}")
                for a, b in (("O", "M"), ("O", "Llinha"), ("O", "Mr"), ("Llinha", "Mr")):
                    L = []
                    for (n, c, v, r), dx in R.items():
                        if n == nome and v == a and (nome, c, b, r) in R:
                            xa, xb = med(dx, q), med(R[(nome, c, b, r)], q)
                            if xa is not None and xb is not None:
                                L.append({"case_id": c, "d": xb - xa})
                    if len(L) < 10:
                        continue
                    f = lambda am: st.mean(l["d"] for l in am)
                    lo, hi = boot_casos(L, f, rotulo=f"B2|{jn.split()[0]}|{nome}|{q}|{b}-{a}" if q == "emerg" else None)
                    print(f"      {b:6} − {a:6} {f(L):+7.2f} [{lo:+.2f}, {hi:+.2f}] (n={len(L)})")
        print()
    with open("data/interno/testes_exploratorios.jsonl", "a", encoding="utf-8") as f:
        for t in TESTES:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "julgar":
        julgar(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sep = sys.argv.index("--")
        resumo(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[sep + 1:])
