"""HDF1 da rodada principal (pré-registro v1, §8; Emenda 13). EXPLORATÓRIO: IC 95%, sem teste, sem previsão.

Reaproveita a reimplementação do piloto (`scripts/hddx_hdf1.py`: árvore do ICD-10-CM FY2026, base de nomes, harrier27b,
busca top-15, prompt do Ap. A.2, casamento do nome, Augment, P/R/F1) sem alterá-la; aqui só mudam as entradas
(respostas da rodada), os caches (data/rodada_v1/hdf1/) e as regras fixadas na Emenda 13:
- Reordenador PRINCIPAL gpt-oss:120b (prompt do artigo, think=medium, como `reordenador_v2.py` v1oss);
  SENSIBILIDADE Olmo-3.1 32B (mesmo prompt, como `hddx_hdf1.py`). Um cache por reordenador, por string única (strip).
- Gabarito PRINCIPAL: `icd10-id` CRU do DDXPlus (release_conditions.json); patologia com mais de um código entra com
  todos; código inexistente no CM entra como está e passa pelo mesmo Augment do piloto (seção achada pela faixa
  da categoria). SENSIBILIDADE: códigos harmonizados (data/interno/hddx/ddxplus_icd10cm.csv).
- Referência: os 5 diagnósticos mais prováveis do DIFFERENTIAL_DIAGNOSIS do DDXPlus (como no piloto).
- Previstos: os 5 primeiros `diagnosticos` de cada resposta (strip); sem JSON ou nada mapeado = Ĉ vazio (P = R = 0).

Uso (da raiz; .venv-interno; passos de GPU sob a trava):
  flock data/interno/gpu.lock .venv-interno/bin/python -I scripts/hdf1_rodada_v1.py candidatos [--n N]
  flock data/interno/gpu.lock .venv-interno/bin/python -I scripts/hdf1_rodada_v1.py reordenar olmo|oss [--n N]
  .venv-interno/bin/python -I scripts/hdf1_rodada_v1.py analisar [--saida DIR]
Teste: acrescentar `--teste --n N` (grava em data/rodada_v1/hdf1_teste/).
Retomável: `reordenar` só chama o modelo para strings fora do cache.
"""
import json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import hddx_hdf1 as H  # noqa: E402

D = RAIZ / "data/rodada_v1"
OUT = D / "hdf1"
CORPUS = RAIZ / "data/corpus/corpus_v1_achados.jsonl"
RESP = [D / "respostas_A.jsonl", D / "respostas_B.jsonl"]
JUIZ = (D / "juiz/cache_olmo_hddx.jsonl", "olmo-3.1:32b-instruct", "hddx")   # faceta principal da Q1
VERSOES = ("O", "M", "AO", "AM", "Mr", "Llinha", "AMr", "ALlinha")
MODELOS = ["Gemma-3-27B", "MedGemma-27B", "Qwen3.6-27B", "MediPhi", "Phi-3.5-mini"]
REORD = {"oss": "gpt-oss:120b", "olmo": "olmo-3.1:32b-instruct"}
COMP = [("M − O", "O", "M", False), ("AO − O", "O", "AO", False), ("AM − AO", "AO", "AM", False),
        ("Llinha − O", "O", "Llinha", True), ("Mr − O", "O", "Mr", True), ("Mr − Llinha", "Llinha", "Mr", True),
        ("AMr − ALlinha", "ALlinha", "AMr", True)]


def arg(nome, padrao=None):
    return sys.argv[sys.argv.index(nome) + 1] if nome in sys.argv else padrao


def ler_respostas():
    R = {}
    for p in RESP:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            k = (r["nome"], r["case_id"], r["versao"], r["rep"])
            assert k not in R, k
            R[k] = None if r["diagnosticos"] is None else [d.strip() for d in r["diagnosticos"][:5]]
    return R


def strings_alvo(R):
    """Strings únicas com letra (ordem estável) + os 49 nomes do DDXPlus (como no piloto)."""
    return list(dict.fromkeys(H.strings_unicas(R) + H.nomes_ddxplus()))


# ---------------------------------------------------------------- GPU: busca (harrier27b) e reordenação
def cmd_candidatos(n=None):
    """Retrieve the nearest ICD diagnosis candidates for each unique prediction."""
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    rot = H.modelo_escolhido()
    assert rot == "harrier27b", rot
    alvo = strings_alvo(ler_respostas())[:n] if n else strings_alvo(ler_respostas())
    nomes, cods = H.ler_base()
    E = np.load(H.DIR / f"emb_{rot}/base_emb_f16.npy")        # base já embutida no piloto (mesmo modelo e base)
    assert E.shape[0] == len(nomes)
    t0 = time.time()
    H.descarregar_ollama()
    tok, mod = H.carregar_emb(rot)
    print(f"{rot} carregado {time.time() - t0:.0f}s; {len(alvo)} consultas", flush=True)
    Q = H.embutir(tok, mod, rot, alvo, consulta=True, lote=64)
    print(f"consultas embutidas {time.time() - t0:.0f}s", flush=True)
    del mod
    torch.cuda.empty_cache()
    Et = torch.from_numpy(E).to(H.DISPOSITIVO).float()
    res = H.buscar(Et, Q, nomes, cods)
    arq = OUT / "candidatos.jsonl"
    with open(arq, "w", encoding="utf-8") as f:
        for t, cs in zip(alvo, res):
            f.write(json.dumps({"texto": t, "candidatos": cs}, ensure_ascii=False) + "\n")
    print(f"fim {time.time() - t0:.0f}s → {arq}", flush=True)


def chamar(qual, dx, nomes):
    """Send one explicitly configured inference request to the local Ollama service."""
    import urllib.request
    user = H.USER_RR.format(dx=dx, cands="\n".join(f"{i + 1}. {c}" for i, c in enumerate(nomes)))
    corpo = {"model": REORD[qual], "stream": False, "format": "json",
             "messages": [{"role": "system", "content": H.SYSTEM_RR}, {"role": "user", "content": user}]}
    if qual == "oss":     # idêntico a reordenador_v2.ollama_oss (v1oss, vencedor no desenvolvimento)
        corpo["think"] = "medium"
        corpo["options"] = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 4096}
    else:                 # idêntico a hddx_hdf1.chamar_ollama
        corpo["options"] = {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 256}
    req = urllib.request.Request(H.OLLAMA, data=json.dumps(corpo).encode(), headers={"Content-Type": "application/json"})
    for t in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read())["message"]["content"]
        except Exception as e:
            print(f"  erro Ollama ({t + 1}/3): {e}", flush=True)
            time.sleep(10)
    return ""


def ler_cache(qual):
    p = OUT / f"mapeamento_{qual}.jsonl"
    return {d["texto"]: d for d in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def cmd_reordenar(qual, n=None):
    """Select an ICD candidate for each diagnosis and persist the mapping cache."""
    cand = [json.loads(l) for l in open(OUT / "candidatos.jsonl", encoding="utf-8")]
    if n:
        cand = cand[:n]
    cache = ler_cache(qual)
    faltam = [c for c in cand if c["texto"] not in cache]
    print(f"{REORD[qual]}: alvo {len(cand)}; em cache {len(cand) - len(faltam)}; a reordenar {len(faltam)}", flush=True)
    H.descarregar_ollama()
    t0 = time.time()
    with open(OUT / f"mapeamento_{qual}.jsonl", "a", encoding="utf-8") as f:
        for i, c in enumerate(faltam):
            cs = c["candidatos"]
            nomes = [x["nome"] for x in cs]
            saida = chamar(qual, c["texto"], nomes)
            nome, st = H.casar(saida, nomes)
            cod = next(x["codigo"] for x in cs if x["nome"] == nome) if nome else None
            f.write(json.dumps({"texto": c["texto"], "reordenador": REORD[qual], "saida": saida, "nome": nome,
                                "codigo": cod, "status": st, "top1_nome": cs[0]["nome"], "top1_codigo": cs[0]["codigo"]},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0 or i == len(faltam) - 1:
                el = time.time() - t0
                print(f"  {i + 1}/{len(faltam)} {el:.0f}s (~{el / (i + 1) * (len(faltam) - i - 1) / 3600:.1f} h restantes)"
                      f" {c['texto']!r} → {nome!r} {cod}", flush=True)
    H.descarregar_ollama()
    print(f"fim {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- análise (CPU)
def gabaritos(arv):
    """{patologia: [códigos]} cru (principal) e harmonizado (sensibilidade)."""
    cru = {}
    for nome, v in json.load(open(H.CONDICOES, encoding="utf-8")).items():
        cru[nome] = [H.norm(x) for x in re.split(r"[,;]", v.get("icd10-id", "")) if x.strip()]
    harm = {p: [c] for p, c in H.ler_patologias().items() if c}
    return cru, harm


def referencias(corpus, gab):
    """Construct the reference differential code sets for the selected DDXPlus cases."""
    import ast, csv
    frozen = RAIZ / "data/reference_codes.json"
    if frozen.exists():
        # Raw DDXPlus reference codes for the selected cases, exported unchanged.
        return json.loads(frozen.read_text(encoding="utf-8")), []
    L = list(csv.reader(open(H.TEST_CSV, encoding="utf-8")))
    cab = L[0]
    ref, fora = {}, []
    for c in corpus:
        row = dict(zip(cab, L[c["fonte"]["linha_test_csv"] + 1]))
        assert row["PATHOLOGY"] == c["patologia"], c["case_id"]
        top5 = [n for n, _ in sorted(ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"]), key=lambda x: -x[1])[:5]]
        if c["patologia"] not in top5:
            fora.append(c["case_id"])
        ref[c["case_id"]] = [x for n in top5 for x in gab[n]]
    return ref, fora


def boot_ic(vals, B=10000, seed=0):
    v = np.asarray(vals, float)
    bs = v[np.random.default_rng(seed).integers(0, len(v), size=(B, len(v)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def cmd_analisar(saida):
    """Aggregate cached predictions into the reported scores and paired contrasts."""
    from julgar import ler_vereditos
    saida.mkdir(parents=True, exist_ok=True)
    arv = H.Arvore()
    ok, _ = H.cmd_testes(arv, saida=lambda s: None)
    assert ok, "reimplementação não reproduz os exemplos do artigo"
    corpus = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    gold = {c["case_id"]: c["patologia"] for c in corpus}
    com_L = {c["case_id"] for c in corpus if c.get("pares_Llinha")}
    R = ler_respostas()
    strs = H.strings_unicas(R)
    cru, harm = gabaritos(arv)
    caches = {q: ler_cache(q) for q in REORD}
    out, res = [], {"versoes": VERSOES, "modelos": MODELOS}
    o = out.append
    o("HDF1 (H-DDx reimplementado; ICD-10-CM FY2026; harrier27b + reordenador) — rodada principal, EXPLORATÓRIO (Emenda 13)")
    o(f"respostas {len(R)}; sem JSON {sum(v is None for v in R.values())}; strings únicas com letra {len(strs)}")
    o("Conferência com os exemplos do artigo: TODOS OK")
    o("")

    # mapeamento
    def previstos(cache):
        return {k: [cache[d]["codigo"] for d in (dx or []) if d in cache and cache[d]["codigo"]] for k, dx in R.items()}

    PREV = {}
    for q, cache in caches.items():
        cob = sum(s in cache for s in strs)
        st = Counter(cache[s]["status"] for s in strs if s in cache)
        top1 = sum(cache[s]["codigo"] == cache[s]["top1_codigo"] for s in strs if s in cache)
        o(f"Mapeamento com {REORD[q]}: {cob}/{len(strs)} strings no cache; status {dict(st)}; "
          f"escolheu o top-1 da busca em {100 * top1 / max(1, cob):.1f}%")
        res[f"mapeamento_{q}"] = {"cobertura": cob, "n_strings": len(strs), "status": dict(st)}
        if cob == len(strs):
            PREV[q] = previstos(cache)
        else:
            o(f"  INCOMPLETO: {REORD[q]} fica fora da análise")
    if "oss" in PREV and "olmo" in PREV:
        a, b = caches["oss"], caches["olmo"]
        eq = sum(a[s]["codigo"] == b[s]["codigo"] for s in strs)
        cat = sum((a[s]["codigo"] or "")[:3] == (b[s]["codigo"] or "")[:3] for s in strs)
        o(f"gpt-oss × Olmo: mesmo código {100 * eq / len(strs):.1f}%; mesma categoria (3 primeiros caracteres) {100 * cat / len(strs):.1f}%")
        res["oss_x_olmo"] = {"codigo": eq / len(strs), "categoria": cat / len(strs)}
    o("")
    if not PREV:
        (saida / "relatorio.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
        print("\n".join(out))
        return

    V = ler_vereditos(*JUIZ)
    falta_j = 0
    acerto = {}
    for k, dx in R.items():
        vs = [V.get((d, gold[k[1]])) for d in (dx or [])]
        falta_j += sum(v is None for v in vs)
        acerto[k] = int("y" in vs)

    combos = [("oss", "cru", "PRINCIPAL"), ("oss", "harm", "sensibilidade: gabarito harmonizado"),
              ("olmo", "cru", "sensibilidade: reordenador Olmo"), ("olmo", "harm", "sensibilidade: Olmo + harmonizado")]
    for q, g, rot in combos:
        if q not in PREV:
            continue
        ref, fora = referencias(corpus, cru if g == "cru" else harm)
        F = {k: H.prf(H.aumentar(arv, ref[k[1]]), H.aumentar(arv, cods)) for k, cods in PREV[q].items()}
        chave = f"{q}_{g}"
        bloco = res[chave] = {"tabela": {}, "contrastes": {}, "ruido": {}, "q3": {}}
        o(f"=== {chave} ({rot}); referência = top-5 do DDx do DDXPlus; casos cuja patologia não está no top-5: {len(fora)}")
        o("HDF1 (HDP/HDR) por modelo × versão (média macro sobre respostas):")
        for m in MODELOS:
            cel = []
            for v in VERSOES:
                xs = [F[k] for k in F if k[0] == m and k[2] == v]
                hp, hr = float(np.mean([x[0] for x in xs])), float(np.mean([x[1] for x in xs]))
                h = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
                bloco["tabela"][f"{m}|{v}"] = {"HDF1": h, "HDP": hp, "HDR": hr, "n": len(xs)}
                cel.append(f"{v} {h:.3f}({hp:.2f}/{hr:.2f})")
            o(f"  {m:13} " + "  ".join(cel))
        o("Contrastes pareados do F1 por resposta (média por caso das diferenças por repetição; IC 95% bootstrap de casos, 10.000, semente 0):")
        for m in MODELOS:
            partes = []
            for rotc, B_, X, soL in COMP:
                dif = defaultdict(list)
                for (mm, c, v, r) in F:
                    if mm == m and v == X and (not soL or c in com_L) and (m, c, B_, r) in F:
                        dif[c].append(F[(m, c, X, r)][2] - F[(m, c, B_, r)][2])
                est, lo, hi = boot_ic([np.mean(x) for x in dif.values()])
                bloco["contrastes"][f"{m}|{rotc}"] = {"media": est, "ic95": [lo, hi], "n_casos": len(dif)}
                partes.append(f"{rotc} {est:+.3f} [{lo:+.3f}; {hi:+.3f}]")
            ru = [abs(F[(m, c, "O", r)][2] - F[(m, c, "O", s)][2]) for c in gold for r, s in ((1, 2), (1, 3), (2, 3))
                  if (m, c, "O", r) in F and (m, c, "O", s) in F]
            bloco["ruido"][m] = float(np.mean(ru))
            o(f"  {m:13} ruído |ΔF1| O_r×O_s {np.mean(ru):.3f} | " + " | ".join(partes))
        o("Q3 (descritivo): F1 por resposta × acerto Top-5 do juiz principal (Olmo, prompt H-DDx):")
        for m in MODELOS + ["todos"]:
            ks = [k for k in F if m == "todos" or k[0] == m]
            x = np.array([F[k][2] for k in ks]); y = np.array([acerto[k] for k in ks], float)
            r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
            bloco["q3"][m] = {"r": r, "F1_acerto1": float(x[y == 1].mean()), "F1_acerto0": float(x[y == 0].mean())}
            o(f"  {m:13} r = {r:+.3f}; F1 médio com acerto {x[y == 1].mean():.3f} / sem acerto {x[y == 0].mean():.3f} (n={len(ks)})")
        o("")
    o(f"pares dx × patologia sem veredito do juiz: {falta_j}")
    (saida / "relatorio.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    json.dump(res, open(saida / "resultados.json", "w"), ensure_ascii=False, indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    if "--teste" in sys.argv:          # testes gravam em data/rodada_v1/hdf1_teste/, nunca nos caches reais
        OUT = D / "hdf1_teste"
    cmd = sys.argv[1]
    n = int(arg("--n")) if arg("--n") else None
    if cmd == "candidatos":
        cmd_candidatos(n)
    elif cmd == "reordenar":
        cmd_reordenar(sys.argv[2], n)
    elif cmd == "analisar":
        cmd_analisar(Path(arg("--saida", str(OUT / "analise"))))
