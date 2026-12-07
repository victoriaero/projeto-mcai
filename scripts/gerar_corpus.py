"""Gera o corpus v0 (versões O/L, M e M ampliada) a partir do dicionário congelado.

Uso: python3 -I scripts/gerar_corpus.py <release_evidences.json> <release_conditions.json> <test.csv> [v0|v1]
Saídas em data/corpus/:
  corpus_v0.jsonl   um caso por linha, com os três textos e a rastreabilidade par–caso
  cotas_v0.csv      cota por patologia, elegíveis (após deduplicação) e sorteados
  pares_v0.csv      frequência de cada par no corpus (§6.1, item 2)
  MANIFESTO_v0.md   parâmetros, MD5 das entradas e das saídas

Decisões aplicadas (protocolo §7 e §8, emenda 4):
- elegibilidade pelos pares ESTRITOS (análise principal); M ampliada é análise secundária;
- Localized edema excluída (0 elegíveis, regra de vazamento); cotas proporcionais à partição
  de teste completa das 48 patologias restantes, arredondamento pelo maior resto;
- registros clinicamente duplicados (mesmos AGE, SEX, PATHOLOGY e EVIDENCES) contam uma vez;
- sorteio sem reposição, semente fixa, dentro de cada patologia;
- sem limite de casos por par (influência avaliada depois, deixando um par de fora).
"""
import ast, csv, hashlib, json, random, re, sys
from collections import Counter, defaultdict

csv.field_size_limit(10**9)
EVJ, CONDJ, TEST = sys.argv[1:4]
V = sys.argv[4] if len(sys.argv) > 4 else "v0"
ALVO = 730
SEMENTE = 20261118
# Opções do piloto (padrão = corpus principal): alvo, semente, corpus a excluir, pasta de saída, prefixo do ID.
#   ... v1 60 20261119 data/corpus/corpus_v1.jsonl data/piloto PL
EXCLUIR, PREFIXO = set(), "C"
if len(sys.argv) > 5:
    ALVO, SEMENTE = int(sys.argv[5]), int(sys.argv[6])
    EXCLUIR = {json.loads(l)["fonte"]["linha_test_csv"] for l in open(sys.argv[7], encoding="utf-8")}
    PREFIXO = sys.argv[9]
EXCLUIDAS = {"Localized edema": "0 pacientes elegíveis: o único par possível (edema) é bloqueado pela regra de vazamento (§5.5)"}
TAB = f"data/dicionario/evidencias_{V}.csv"
DIC = f"data/dicionario/dicionario_{V}.csv"
OUT = sys.argv[8] if len(sys.argv) > 8 else "data/corpus"

def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()

# ---------- entradas congeladas ----------
manifesto_dic = open(f"data/dicionario/CONGELADO_{V}.md", encoding="utf-8").read()
for p in (TAB, DIC):
    assert md5(p) in manifesto_dic, f"{p} difere do dicionário congelado"
ev = json.load(open(EVJ, encoding="utf-8"))
cond = json.load(open(CONDJ, encoding="utf-8"))
tab = {r["evidence_id"]: r for r in csv.DictReader(open(TAB, encoding="utf-8"))}
dic = {r["par_id"]: r for r in csv.DictReader(open(DIC, encoding="utf-8"))}
patologias = sorted({c["cond-name-eng"] for c in cond.values()})

def ids(s):
    return [x for x in s.split(";") if x]

estritos = {e: ids(r["pares_estritos"]) for e, r in tab.items() if r["pares_estritos"]}
aproximados = {e: ids(r["pares_aproximados"]) for e, r in tab.items() if r["pares_aproximados"]}

# ---------- leitura e regras de decodificação ----------
def agrupar(evidencias):
    """Agrupa valores por evidência, preservando a ordem da primeira ocorrência (§8.3)."""
    vals = {}
    for x in evidencias:
        k, _, v = x.partition("_@_")
        vals.setdefault(k, []).append(v)
    return vals

def omitida(e, vs, vals):
    """§8.5: atributo não binário só com valor padrão e sem a pergunta principal é omitido.
    (Antecedentes binários cujo code_question aponta para código inexistente são perguntas
    independentes e não entram nesta regra.)"""
    x = ev[e]
    principal = x["code_question"]
    if principal == e or principal in vals or x["data_type"] == "B":
        return False
    return all(v == str(x["default_value"]) for v in vs)

def aplicavel(e, vs, vals):
    """Mesma regra de scripts/elegibilidade.py: valor diferente do padrão e principal presente."""
    x = ev[e]
    if x["data_type"] != "B" and all(v == str(x["default_value"]) for v in vs):
        return False
    principal = x["code_question"]
    return not (principal and principal != e and principal not in vals)

SIM_NAO = {"Y": "Yes", "N": "No"}  # códigos Y/N do DDXPlus (sim/não)

def resposta(e, vs):
    """Decode a DDXPlus evidence value into the response text used in the corpus."""
    x = ev[e]
    if x["data_type"] == "B":
        return "Yes"
    vm = x["value_meaning"] or {}
    if vm:
        txt = [vm[v]["en"] for v in vs]
        return "; ".join(SIM_NAO.get(t, t) for t in txt)
    esc = tab[e]["escala"]
    assert esc, e
    return "; ".join(f"{v} (scale: {esc})" for v in vs)

def serializar(r, coluna):
    """Serialize one patient record while preserving the original evidence order."""
    vals = agrupar(ast.literal_eval(r["EVIDENCES"]))
    sexo = {"F": "Female", "M": "Male"}[r["SEX"]]
    linhas = [f"Age: {r['AGE']}", f"Sex: {sexo}", ""]
    blocos = []
    for e, vs in vals.items():
        if omitida(e, vs, vals):
            continue
        linhas += [f"Q: {tab[e][coluna]}", f"A: {resposta(e, vs)}"]
        blocos.append(e)
    return "\n".join(linhas), blocos, vals

# ---------- população elegível ----------
tot = Counter()
elegiveis = defaultdict(list)
vistos = set()
dup = Counter()
for i, r in enumerate(csv.DictReader(open(TEST, encoding="utf-8"))):
    pat = r["PATHOLOGY"]
    tot[pat] += 1
    if pat in EXCLUIDAS:
        continue
    vals = agrupar(ast.literal_eval(r["EVIDENCES"]))
    if not any(e in estritos and aplicavel(e, vs, vals) for e, vs in vals.items()):
        continue
    chave = (r["AGE"], r["SEX"], pat, r["EVIDENCES"])
    if chave in vistos:
        dup[pat] += 1
        continue
    vistos.add(chave)
    if i in EXCLUIR:
        continue
    r["_linha"] = i
    elegiveis[pat].append(r)

# ---------- cotas: maior resto sobre a partição completa das patologias mantidas ----------
mantidas = sorted(p for p in tot if p not in EXCLUIDAS)
base = sum(tot[p] for p in mantidas)
exato = {p: ALVO * tot[p] / base for p in mantidas}
cota = {p: int(exato[p]) for p in mantidas}
for p in sorted(mantidas, key=lambda p: (-(exato[p] - cota[p]), p))[: ALVO - sum(cota.values())]:
    cota[p] += 1
inviaveis = [p for p in mantidas if cota[p] > len(elegiveis[p])]
assert not inviaveis, f"cotas sem elegíveis suficientes (§7.6): {inviaveis}"

# ---------- sorteio ----------
rng = random.Random(SEMENTE)
amostra = []
for p in mantidas:
    amostra += rng.sample(elegiveis[p], cota[p])
amostra.sort(key=lambda r: r["_linha"])

# ---------- construção e verificações ----------
nome_re = re.compile("|".join(re.escape(n.lower()) for n in patologias))
casos = []
freq_M, freq_A = Counter(), Counter()
for n, r in enumerate(amostra, 1):
    O, blocos, vals = serializar(r, "pergunta_O_L")
    M, b2, _ = serializar(r, "pergunta_M")
    A, b3, _ = serializar(r, "pergunta_M_ampliada")
    assert blocos == b2 == b3
    lo, lm, la = O.split("\n"), M.split("\n"), A.split("\n")
    assert len(lo) == len(lm) == len(la)
    for a, b, c in zip(lo, lm, la):
        if not a.startswith("Q: "):
            assert a == b == c, "fora das perguntas, as versões devem ser idênticas"
    pares_M = [pid for e in blocos for pid in estritos.get(e, [])]
    pares_A = pares_M + [pid for e in blocos for pid in aproximados.get(e, [])]
    # cada diferença de linha corresponde a uma pergunta com par, e vice-versa
    difM = {blocos[(j - 3) // 2] for j, (a, b) in enumerate(zip(lo, lm)) if a != b}
    assert difM == {e for e in blocos if e in estritos}
    difA = {blocos[(j - 3) // 2] for j, (a, c) in enumerate(zip(lo, la)) if a != c}
    assert difA == {e for e in blocos if e in estritos or e in aproximados}
    assert M != O
    # vazamento: nenhum nome de patologia aparece em M/M ampliada sem aparecer em O
    assert set(nome_re.findall(M.lower())) <= set(nome_re.findall(O.lower()))
    assert set(nome_re.findall(A.lower())) <= set(nome_re.findall(O.lower()))
    aplic = [e for e in blocos if e in estritos and aplicavel(e, vals[e], vals)]
    freq_M.update(pares_M); freq_A.update(pares_A)
    casos.append({
        "case_id": f"{PREFIXO}{n:04d}",
        "fonte": {"particao": "test (en)", "linha_test_csv": r["_linha"]},
        "patologia": r["PATHOLOGY"],
        "idade": int(r["AGE"]),
        "sexo": r["SEX"],
        "evidencia_inicial": r["INITIAL_EVIDENCE"],
        "evidencia_inicial_substituida_M": r["INITIAL_EVIDENCE"] in estritos,
        "evidencia_inicial_substituida_M_ampliada": r["INITIAL_EVIDENCE"] in estritos or r["INITIAL_EVIDENCE"] in aproximados,
        "n_perguntas": len(blocos),
        "pares_M": pares_M,
        "pares_M_aplicaveis_elegibilidade": [pid for e in aplic for pid in estritos[e]],
        "pares_M_ampliada": pares_A,
        "n_perguntas_substituidas_M": len(difM),
        "n_perguntas_substituidas_M_ampliada": len(difA),
        "dicionario": V,
        "texto_O": O,
        "texto_L": O,  # L ≡ O: todo trecho L vem do texto original
        "texto_M": M,
        "texto_M_ampliada": A,
    })

# ---------- saídas ----------
import os
os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/corpus_{V}.jsonl", "w", encoding="utf-8") as f:
    for c in casos:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
sorteados = Counter(c["patologia"] for c in casos)
with open(f"{OUT}/cotas_{V}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["patologia", "pacientes_teste", "cota_exata", "cota", "elegiveis_dedup", "duplicatas_removidas", "sorteados", "observacao"])
    for p in sorted(tot):
        if p in EXCLUIDAS:
            w.writerow([p, tot[p], "", 0, 0, 0, 0, "excluída: " + EXCLUIDAS[p]])
        else:
            w.writerow([p, tot[p], f"{exato[p]:.2f}", cota[p], len(elegiveis[p]), dup[p], sorteados[p], ""])
with open(f"{OUT}/pares_{V}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["par_id", "camada", "evidence_id", "trecho_L", "trecho_M", "casos_M", "casos_M_ampliada"])
    for pid in sorted(dic):
        d = dic[pid]
        w.writerow([pid, d["camada"], d["evidence_id"], d["trecho_L"], d["trecho_M"], freq_M[pid], freq_A[pid]])

def n_efetivo(fr):
    t = sum(fr.values())
    return t * t / sum(v * v for v in fr.values())

nsub = Counter(min(c["n_perguntas_substituidas_M"], 5) for c in casos)
nsubA = Counter(min(c["n_perguntas_substituidas_M_ampliada"], 5) for c in casos)
ini = sum(c["evidencia_inicial_substituida_M"] for c in casos)
resumo = f"""# Corpus {V} — manifesto

Gerado por `scripts/gerar_corpus.py`. Não alterar à mão: qualquer mudança gera nova versão.

## Entradas

| Arquivo | MD5 |
|---|---|
| test.csv (DDXPlus, partição de teste em inglês) | `{md5(TEST)}` |
| release_evidences.json | `{md5(EVJ)}` |
| release_conditions.json | `{md5(CONDJ)}` |
| data/dicionario/evidencias_{V}.csv | `{md5(TAB)}` |
| data/dicionario/dicionario_{V}.csv | `{md5(DIC)}` |

## Parâmetros

- Alvo: {ALVO} pacientes; semente: {SEMENTE}; sorteio sem reposição dentro de cada patologia.
- Elegibilidade: ao menos um par **estrito** aplicável (valor diferente do padrão e pergunta principal presente).
- Cotas proporcionais à partição de teste completa das {len(mantidas)} patologias mantidas (base = {base} pacientes), arredondamento pelo maior resto.
- Excluída: {"; ".join(f"{p} ({m})" for p, m in EXCLUIDAS.items())}.{f"""
- Piloto: excluídos do sorteio os {len(EXCLUIR)} pacientes de `{sys.argv[7]}` (e as duplicatas clínicas deles).""" if EXCLUIR else ""}
- Duplicatas clínicas (mesmos AGE, SEX, PATHOLOGY e EVIDENCES) contadas uma vez: {sum(dup.values())} registros removidos do grupo elegível.

## Saídas

| Arquivo | Conteúdo | MD5 |
|---|---|---|
| corpus_{V}.jsonl | {len(casos)} casos × (O, L, M, M ampliada) | `{md5(f"{OUT}/corpus_{V}.jsonl")}` |
| cotas_{V}.csv | cotas e sorteados por patologia | `{md5(f"{OUT}/cotas_{V}.csv")}` |
| pares_{V}.csv | frequência de cada par | `{md5(f"{OUT}/pares_{V}.csv")}` |

## Descrição

- Casos: {len(casos)}; patologias representadas: {len(sorteados)}; patologias com cota 0 pelo arredondamento: {[p for p in mantidas if cota[p] == 0]}.
- Perguntas substituídas por caso em M (5 = 5+): {dict(sorted(nsub.items()))}.
- Perguntas substituídas por caso em M ampliada (5 = 5+): {dict(sorted(nsubA.items()))}.
- Pares estritos usados: {sum(1 for p in freq_M if freq_M[p])} de {sum(1 for d in dic.values() if d['camada'] == 'estrito')}; número efetivo de pares (M): {n_efetivo(freq_M):.1f}.
- Evidência inicial substituída em M: {ini} casos ({100 * ini / len(casos):.1f}%).

## Verificações automáticas (todas passaram)

1. MD5 do dicionário e da tabela de evidências conferem com `CONGELADO_{V}.md`.
2. As versões têm as mesmas linhas, na mesma ordem; idade, sexo e todas as respostas são idênticas.
3. Em cada caso, as perguntas que diferem de O são exatamente as que têm par (estrito em M; estrito ou aproximado em M ampliada).
4. M difere de O em todos os casos.
5. Nenhum nome das 49 patologias aparece em M ou M ampliada sem aparecer também em O.
6. Toda cota foi preenchida com elegíveis distintos.
"""
open(f"{OUT}/MANIFESTO_{V}.md", "w", encoding="utf-8").write(resumo)
print(resumo)
