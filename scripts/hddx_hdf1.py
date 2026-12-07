"""Métrica hierárquica HDF1 do H-DDx (Lim et al. 2025, arXiv:2510.03700) reimplementada para o piloto.

O código e as tabelas do H-DDx não são públicos; esta é uma reimplementação a partir do texto do artigo (§3.2,
§3.3, Ap. A). Tudo aqui é EXPLORATÓRIO e usa só o PILOTO (nunca data/corpus/).

Uso (da raiz do projeto; Python `.venv-interno/bin/python -I`; passos com GPU sob `flock data/interno/gpu.lock`):
  python -I scripts/hddx_hdf1.py base                 # lê o XML do ICD-10-CM e grava a base de conhecimento
  python -I scripts/hddx_hdf1.py testes               # testes de unidade com os exemplos do artigo (Tab. 3 e 8)
  flock data/interno/gpu.lock python -I scripts/hddx_hdf1.py embeddings   # harrier: base + todas as consultas
  flock data/interno/gpu.lock python -I scripts/hddx_hdf1.py reordenar [--casos N]  # Olmo no Ollama (cache)
  python -I scripts/hddx_hdf1.py patologias           # tabela das 49 patologias do DDXPlus → ICD-10-CM
  python -I scripts/hddx_hdf1.py validacao            # planilha cega de 101 strings + chave
  python -I scripts/hddx_hdf1.py analisar [--casos N] # HDF1, contrastes, testes primários, resumo

Método
- Versão da classificação: ICD-10-CM FY2026 (CDC/NCHS, domínio público), arquivo tabular XML
  (data/raw/icd10cm/icd10cm-tabular-2026.xml, do zip "icd10cm-table and index-2026.zip" baixado de
  https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2026/ em 2026-11-19;
  MD5 zip 0b8fa0f607778613fde4969dd4e20e54, MD5 xml 0a0175f7293cdbaff1988813907a03b2). Escolhemos o CM
  porque os códigos do artigo têm cara de CM (ex.: seção "I10-I1A", R04.89, G93.32, U07.1).
- Árvore: capítulo (faixa do capítulo, ex. "J00-J99") → seção (id da seção no XML, ex. "J09-J18"; algumas
  seções do CM têm id de um só código, ex. "B20") → categoria (3 caracteres) → subcategorias (cada prefixo
  pontuado é um nó: L03.90 → L03.9 → L03). Não há raiz acima dos capítulos. Os nós são identificados por
  (nível, código). Seção = a seção que CONTÉM a categoria diretamente no XML (a mais interna: o CM tem seções
  aninhadas, ex. M40-M54 ⊃ M45-M49; só a interna entra — é o que reproduz o Caso 4 do artigo). Seção de um só
  código (ex. "B20", "C50", "M04"): conta com DOIS nós de seção além da categoria (secao_unica_dupla=True);
  sem isso o Caso 3 do artigo dá 0,2000/0,8000 em vez de 0,1935/0,7692; com isso os 8 exemplos das Tabelas
  3 e 8 batem (regra inferida dos números do artigo, não descrita no texto). Códigos-faixa previstos
  (ex. "A15-A19") entram como nó de seção (+ capítulo). Categoria fora do CM: seção achada pela faixa.
- HDF1 (§3.3): C = Augment(D), Ĉ = Augment(D̂) (conjuntos; duplicatas colapsam). HDP = média sobre respostas de
  |C∩Ĉ|/|Ĉ|; HDR = média de |C∩Ĉ|/|C|; HDF1 = 2·HDP·HDR/(HDP+HDR) (média macro primeiro, harmônica depois).
  F1 por resposta = 2PR/(P+R) (0 se P = R = 0), usado nos contrastes pareados. HDF1 por nível: os códigos são
  truncados no capítulo / seção / categoria (código-faixa sem nó no nível pedido sai desse nível).
  Resposta sem JSON (diagnosticos null) ou sem nenhum diagnóstico mapeado = Ĉ vazio: P = R = 0 (contado).
- Mapeamento texto → código (§3.2, Ap. A): base = nome de cada capítulo, seção e código + TODOS os termos de
  inclusão (cada termo uma entrada {nome, código}); nomes idênticos são embutidos uma vez e ficam com o
  primeiro código na ordem do XML (o mais geral). Modelo de embedding ESCOLHIDO POR DESEMPENHO MEDIDO (subcomando
  `gabarito` + `embeddings <modelo>` + `selecionar`): 1.000 termos do índice alfabético do ICD-10-CM FY2026
  (termos principais e subtermos de nível 1 com código existente no tabular; semente 20261119) como consultas,
  removendo da base a entrada de texto idêntico (normalizado); recall@1/5/15 do código exato e da categoria;
  2º gabarito: 48 nomes do DDXPlus com icd10-id existente no CM. Candidatos (MODELOS_EMB): harrier27b,
  qwen3emb06b (Qwen3-Embedding-0.6B, instrução de consulta do model card), sapbert (SapBERT, [CLS], max 64
  tokens). Regra: maior exato@15 no índice (desempate categoria@15, depois dimensão). Escolhido: harrier27b
  (data/interno/hddx/modelo_embedding.txt). Similaridades sempre em float32; matrizes guardadas em float16.
  Modelos pequenos podem rodar em CPU (HDDX_DISPOSITIVO=cpu). Embeddings do Harrier: microsoft/harrier-oss-v1-27b local
  (Gemma3TextModel; tokenizador padrão com BOS+EOS, pooling do último token, normalização L2, como no
  1_Pooling/modules.json e no README). Consultas recebem a instrução recomendada pelo README
  ("Instruct: <tarefa>\\nQuery: "), com a tarefa INSTRUCAO abaixo; documentos sem instrução (README).
  O artigo usou text-embedding-3-large (fechado). Busca por cosseno → top-15 nomes distintos.
  Reordenador: olmo-3.1:32b-instruct no Ollama (temperatura 0, seed 0, num_ctx 4096, format=json), com o
  prompt do Ap. A.2 (o artigo usou gpt-4o). O nome devolvido é casado com o candidato (exato; senão sem
  diferença de maiúsculas/espaços; senão "não mapeado"). Strings sem nenhuma letra (",", ". .") não são
  mapeadas (não mapeado). Cache por string única (após strip) em data/interno/hddx/mapeamento.jsonl.
- Referência D_i: DDx do próprio DDXPlus (test.csv, linha `linha_test_csv + 1` com o cabeçalho como linha 0;
  conferido PATHOLOGY == patologia). Principal: os 5 itens mais prováveis de DIFFERENTIAL_DIAGNOSIS
  (SUPOSIÇÃO: o artigo mostra 5 itens e não diz o critério). Sensibilidade: (a) só a patologia final;
  (b) o DDx inteiro. As 49 patologias vão para o ICD-10-CM pela tabela data/interno/hddx/ddxplus_icd10cm.csv
  (icd10-id do release_conditions.json quando existe no CM; senão o pipeline; casos marcados para revisão).
- Previstos D̂_i: os 5 primeiros `diagnosticos` de cada resposta do piloto (O, M, Llinha, Mr, AO, AM,
  ALlinha, AMr; MediPhi só com formato_forcado).

Desfechos
- HDP, HDR, HDF1 por modelo × versão (e por nível; e com as referências de sensibilidade).
- Contrastes pareados (mesmo caso e repetição) do F1 por resposta: M − O, Llinha − O, Mr − O, Mr − Llinha,
  AO − O (e os análogos no formato achados), média por caso, IC 95% por bootstrap de casos (semente 0).
  Ruído O_r × O_s. Correlação (por resposta) entre F1 e o acerto Top-5 do juiz Olmo (juiz_olmo.jsonl).
- Testes primários (definidos antes de ver os resultados), em data/interno/testes_hddx.jsonl:
  por modelo, F1 por resposta Mr − Llinha e AO − O (20000 reamostras, p bootstrap bilateral).
- data/interno/resumo_hddx.txt.
"""
import ast, csv, json, re, sys, time, random, unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
XML = RAIZ / "data/raw/icd10cm/icd10cm-tabular-2026.xml"
DIR = RAIZ / "data/interno/hddx"
CORPUS = RAIZ / "data/piloto/corpus_v1_achados.jsonl"
TEST_CSV = RAIZ / "data/raw/ddxplus/test.csv"
CONDICOES = RAIZ / "data/raw/ddxplus/release_conditions.json"
JUIZ = RAIZ / "data/piloto/juiz_olmo.jsonl"
RESPOSTAS = ["respostas.jsonl", "respostas_b.jsonl", "respostas_c.jsonl", "respostas_Llinha_a.jsonl",
             "respostas_Llinha_b.jsonl", "respostas_achados_a.jsonl", "respostas_achados_b.jsonl",
             "respostas_achados_c.jsonl"]
VERSOES = ("O", "M", "Llinha", "Mr", "AO", "AM", "ALlinha", "AMr")
HARRIER = str(RAIZ / "models/harrier-oss-v1-27b")
TAREFA = "Given a diagnosis name, retrieve the ICD-10-CM disease name that best matches it"
INSTRUCAO = "Instruct: " + TAREFA + "\nQuery: "
OLLAMA = "http://localhost:11434/api/chat"
REORDENADOR = "olmo-3.1:32b-instruct"
K = 15
import os
DISPOSITIVO = os.environ.get("HDDX_DISPOSITIVO", "cuda:0")   # modelos pequenos podem rodar em CPU (sem trava)
SYSTEM_RR = ("You are a careful, deterministic assistant.\n"
             "Given one pathology/disease name and a list of candidate disease names,\n"
             "you must select exactly one item strictly from the given\n"
             "candidate list. Return JSON with a single key icd_name.\n"
             "Do not add any other keys.")
USER_RR = ("Patient pathology: {dx}\n\nCandidates (choose exactly one from these names):\n{cands}\n\n"
           "Instruction: Pick the single best candidate by name only.\nOutput JSON only.")


# ---------------------------------------------------------------- árvore do ICD-10-CM
class Arvore:
    """Represent ICD hierarchy nodes and the ancestor sets used for hierarchical scoring."""
    def __init__(self, xml=XML):
        """Initialize the hierarchy from the supplied ICD tabular XML."""
        raiz = ET.parse(xml).getroot()
        self.capitulos = []          # (faixa, desc)
        self.secoes = {}             # id → (first, last, capitulo, desc)
        self.codigos = {}            # código pontuado → desc
        self.entradas = []           # {nome, codigo, tipo}
        self.sec_de_cat = {}         # categoria → seção que a contém diretamente no XML (a mais interna)
        for cap in raiz.iter("chapter"):
            desc = cap.findtext("desc").strip()
            faixa = re.search(r"\(([A-Z0-9]{3}-[A-Z0-9]{3})\)\s*$", desc).group(1)
            self.capitulos.append((faixa, desc))
            self.entradas.append({"nome": re.sub(r"\s*\([A-Z0-9]{3}-[A-Z0-9]{3}\)\s*$", "", desc),
                                  "codigo": faixa, "tipo": "capitulo"})
            refs = {r.get("id"): (r.get("first"), r.get("last")) for r in cap.iter("sectionRef")}
            for sec in cap.findall("section"):
                sid = sec.get("id")
                fl = refs.get(sid) or (tuple(sid.split("-")) if "-" in sid else (sid, sid))
                sdesc = (sec.findtext("desc") or "").strip()
                self.secoes[sid] = (fl[0], fl[1], faixa, sdesc)
                self.entradas.append({"nome": sdesc, "codigo": sid, "tipo": "secao"})
                for d in sec.iter("diag"):
                    if "." not in d.findtext("name"):
                        self.sec_de_cat[d.findtext("name").strip()] = sid
                    cod, ddesc = d.findtext("name").strip(), d.findtext("desc").strip()
                    self.codigos[cod] = ddesc
                    self.entradas.append({"nome": ddesc, "codigo": cod, "tipo": "codigo"})
                    for inc in d.findall("inclusionTerm"):
                        for n in inc.findall("note"):
                            self.entradas.append({"nome": n.text.strip(), "codigo": cod, "tipo": "inclusao"})
        self.cap_faixas = {f for f, _ in self.capitulos}
        # categoria → seção (pelas faixas; seções do CM não se sobrepõem)
        self._sec_ord = sorted(self.secoes.items(), key=lambda kv: kv[1][0])

    def secao_de(self, cat):
        if cat in self.sec_de_cat:
            return self.sec_de_cat[cat]
        cands = [(b != a, a, sid) for sid, (a, b, cap, _) in self._sec_ord if a <= cat <= b]
        return max(cands)[2] if cands else None   # categoria fora do CM: a faixa que a contém (a última aberta)

    def capitulo_de(self, cat):
        for f, _ in self.capitulos:
            a, b = f.split("-")
            if a <= cat <= b:
                return f
        return None

    def existe(self, cod):
        cod = norm(cod)
        return cod in self.codigos or cod in self.secoes or cod in self.cap_faixas

    def ancestrais(self, cod, por_string=False, secao_unica_dupla=True):
        """Nós de Augment({cod}) — o próprio código e todos os ancestrais até o capítulo."""
        cod = norm(cod)
        if not cod:
            return set()
        nos = set()
        if cod in self.cap_faixas:
            nos.add(("cap", cod))
        elif "-" in cod or (cod in self.secoes and cod not in self.codigos):
            a = cod.split("-")[0]
            nos |= {("sec", cod), ("cap", self.capitulo_de(a))}
        else:
            s = cod.replace(".", "")
            cat = s[:3]
            for k in range(3, len(s) + 1):
                nos.add(("cod", cat + ("." + s[3:k] if k > 3 else "")))
            sec = self.secao_de(cat)
            if sec:
                nos.add(("sec", sec))
                if secao_unica_dupla and "-" not in sec:   # hipótese do artigo para B20 (ver testes)
                    nos.add(("sec", sec + "-" + sec))
            nos.add(("cap", self.capitulo_de(cat)))
        nos.discard(("cap", None))
        if por_string:
            return {c for _, c in nos}
        return nos

    def nivel(self, cod, nivel):
        """Trunca o código no nível 'cap' | 'sec' | 'cat'; None se não houver nó nesse nível."""
        cod = norm(cod)
        nos = self.ancestrais(cod, secao_unica_dupla=False)
        if nivel == "cat":
            c = [x for t, x in nos if t == "cod" and len(x) == 3]
            return c[0] if c else None
        c = [x for t, x in nos if t == nivel]
        return c[0] if c else None


def norm(cod):
    cod = (cod or "").strip().upper().replace(" ", "")
    if "-" not in cod and len(cod) > 3 and "." not in cod:
        cod = cod[:3] + "." + cod[3:]
    return cod


def aumentar(arv, codigos, **kw):
    s = set()
    for c in codigos:
        s |= arv.ancestrais(c, **kw)
    return s


def prf(C, Ch):
    if not Ch or not C:
        return 0.0, (len(C & Ch) / len(C) if C else 0.0), 0.0
    i = len(C & Ch)
    p, r = i / len(Ch), i / len(C)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def hdf1(pares):
    """pares = [(C, Ĉ)] → (HDP, HDR, HDF1) com média macro primeiro."""
    P = [prf(C, Ch)[0] for C, Ch in pares]
    R = [prf(C, Ch)[1] for C, Ch in pares]
    hp, hr = float(np.mean(P)), float(np.mean(R))
    return hp, hr, (2 * hp * hr / (hp + hr) if hp + hr else 0.0)


# ---------------------------------------------------------------- testes de unidade (artigo)
CASOS_ARTIGO = [  # (rótulo, referência, previstos, HDF1 do artigo)
    ("Caso 1 GPT-4o", ["J40", "C34", "A15", "J47", "J81.0"], ["J47", "R04.89", "J44.9", "I26", "J16.8"], 0.2069),
    ("Caso 1 MediPhi", ["J40", "C34", "A15", "J47", "J81.0"], ["J18", "J40", "A15-A19", "I26", "C34.90"], 0.5714),
    ("Caso 2 Gemma3-27B", ["S22.9", "J40", "A37", "I26", "I21"], ["R09.1", "R07.82", "M94.0", "I26", "I30"], 0.1935),
    ("Caso 2 MedGemma-27B", ["S22.9", "J40", "A37", "I26", "I21"], ["I26", "R09.1", "M94.0", "S22.3", "I21"], 0.5000),
    ("Caso 3 Gemma3-4B", ["J06.9", "J11.1", "J18", "J40", "B20"], ["A87", "J01.9", "J02", "U07.1", "L03.90"], 0.1935),
    ("Caso 3 Claude-Sonnet-4", ["J06.9", "J11.1", "J18", "J40", "B20"], ["J11.1", "J06.9", "J01.9", "J18", "J40"], 0.7692),
    ("Caso 4 Gemma3-12B", ["I21", "M34", "D64.9", "C34", "G24.02"], ["M79.7", "I10-I1A", "M45", "M54.12", "M26.6"], 0.1212),
    ("Caso 4 GPT-4o-mini", ["I21", "M34", "D64.9", "C34", "G24.02"], ["M79.7", "G93.32", "M06.9", "M35.3", "M45"], 0.1714),
]


def cmd_testes(arv=None, saida=print):
    """Check hierarchy operations against the worked metric examples."""
    arv = arv or Arvore()
    linhas, ok_obrig = [], True
    obrig = {r for r, *_ in CASOS_ARTIGO}   # os 8 exemplos (os 4 pedidos + os demais das Tab. 3 e 8)
    for rot, ref, prev, alvo in CASOS_ARTIGO:
        res = []
        for kw in ({}, {"por_string": True}, {"secao_unica_dupla": False}):
            C, Ch = aumentar(arv, ref, **kw), aumentar(arv, prev, **kw)
            res.append((prf(C, Ch)[2], len(C), len(Ch), len(C & Ch)))
        f, fs, fd = res[0][0], res[1][0], res[2][0]
        bate = abs(f - alvo) < 5e-5
        if rot in obrig and not bate:
            ok_obrig = False
        linhas.append(f"  {rot:24} artigo {alvo:.4f} | nós (nível,código) {f:.4f} (|C|={res[0][1]} |Ĉ|={res[0][2]} "
                      f"∩={res[0][3]}) {'OK' if bate else 'DIFERE'} | var. nós por string {fs:.4f} | var. sem nó extra na seção de código único {fd:.4f}"
                      f"{' OK' if abs(fd - alvo) < 5e-5 else ''}")
    # testes estruturais
    assert arv.ancestrais("L03.90") == {("cod", "L03.90"), ("cod", "L03.9"), ("cod", "L03"),
                                        ("sec", "L00-L08"), ("cap", "L00-L99")}
    assert len(arv.ancestrais("B20")) == 4 and len(arv.ancestrais("B20", secao_unica_dupla=False)) == 3
    assert arv.ancestrais("M45") == {("cod", "M45"), ("sec", "M45-M49"), ("cap", "M00-M99")}
    assert arv.ancestrais("J11") == {("cod", "J11"), ("sec", "J09-J18"), ("cap", "J00-J99")}
    assert arv.ancestrais("I10-I1A") == {("sec", "I10-I1A"), ("cap", "I00-I99")}
    assert prf(set(), {("cap", "J00-J99")})[2] == 0.0
    assert abs(hdf1([({1, 2}, {1}), ({1}, {1, 2})])[2] - 0.75) < 1e-12
    saida("Testes com os exemplos do artigo (F1 por caso = HDF1 com N = 1):")
    for l in linhas:
        saida(l)
    saida(f"  os 8 exemplos das Tabelas 3 e 8: {'TODOS OK' if ok_obrig else 'FALHA'}")
    return ok_obrig, linhas


# ---------------------------------------------------------------- base de conhecimento
def cmd_base():
    """Construct the ICD names and code lookup database from the source release."""
    arv = Arvore()
    DIR.mkdir(parents=True, exist_ok=True)
    nomes, cod_de = [], {}
    dup = 0
    for e in arv.entradas:
        if e["nome"] in cod_de:
            dup += cod_de[e["nome"]] != e["codigo"]
            continue
        cod_de[e["nome"]] = e["codigo"]
        nomes.append(e["nome"])
    with open(DIR / "base_icd10cm.jsonl", "w", encoding="utf-8") as f:
        for e in arv.entradas:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(DIR / "base_nomes.jsonl", "w", encoding="utf-8") as f:
        for n in nomes:
            f.write(json.dumps({"nome": n, "codigo": cod_de[n]}, ensure_ascii=False) + "\n")
    c = Counter(e["tipo"] for e in arv.entradas)
    print(f"entradas: {len(arv.entradas)} {dict(c)}; nomes únicos: {len(nomes)}; nomes repetidos com outro código: {dup}")


def ler_base():
    B = [json.loads(l) for l in open(DIR / "base_nomes.jsonl", encoding="utf-8")]
    return [b["nome"] for b in B], [b["codigo"] for b in B]


# ---------------------------------------------------------------- dados do piloto
def ler_corpus():
    return [json.loads(l) for l in open(CORPUS, encoding="utf-8")]


def ler_respostas():
    """Read experiment responses while preserving keys for patient and repetition."""
    R = {}
    for p in RESPOSTAS:
        for l in open(RAIZ / "data/piloto" / p, encoding="utf-8"):
            r = json.loads(l)
            if r["nome"] == "MediPhi" and not r.get("formato_forcado"):
                continue
            k = (r["nome"], r["case_id"], r["versao"], r["rep"])
            assert k not in R, k
            R[k] = None if r["diagnosticos"] is None else [d.strip() for d in r["diagnosticos"][:5]]
    return R


def tem_letra(s):
    return any(ch.isalpha() for ch in s)


def strings_unicas(R, casos=None):
    """Collect distinct diagnostic strings requiring classification or mapping."""
    S = []
    vistos = set()
    for (m, c, v, rep), dx in sorted(R.items()):
        if casos is not None and c not in casos or dx is None:
            continue
        for d in dx:
            if d not in vistos and tem_letra(d):
                vistos.add(d); S.append(d)
    return S


def nomes_ddxplus():
    return list(json.load(open(CONDICOES, encoding="utf-8")).keys())


# ---------------------------------------------------------------- embeddings (GPU) e seleção do modelo
MODELOS_EMB = {
    # rótulo: (caminho, pooling, prefixo de consulta, dtype, max_length, padding_side)
    "harrier27b": (HARRIER, "ultimo", INSTRUCAO, "bf16", 512, None),
    "qwen3emb06b": (str(RAIZ / "modelos/emb/qwen3-embedding-0.6b"), "ultimo",
                    "Instruct: " + TAREFA + "\nQuery:", "f32", 512, "left"),
    "sapbert": (str(RAIZ / "modelos/emb/sapbert"), "cls", "", "f32", 64, None),
}


def norm_txt(s):
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", unicodedata.normalize("NFKD", s).casefold())).strip()


def cmd_gabarito():
    """Gabarito automático do índice alfabético (ICD-10-CM FY2026): termos principais e subtermos de nível 1
    com código definido que exista no tabular; sorteio de 1.000 (semente 20261119)."""
    arv = Arvore()
    raiz = ET.parse(RAIZ / "data/raw/icd10cm/icd10cm-index-2026.xml").getroot()
    conect = ("with", "without", "due to", "in ", "of ", "following", "complicat", "see", "and ", "by ", "from",
              "during", "after", "associated", "NEC", "NOS")

    def titulo(el):
        t = el.find("title")
        return re.sub(r"\s+", " ", (t.text or "")).strip() if t is not None else ""

    itens = []
    for mt in raiz.iter("mainTerm"):
        tp = titulo(mt)
        c = mt.findtext("code")
        if c and norm(c) in arv.codigos and tp:
            itens.append((tp, norm(c), 0))
        for t in mt.findall("term"):
            ts = titulo(t)
            c = t.findtext("code")
            if c and norm(c) in arv.codigos and ts and not ts.startswith(conect) and tp:
                itens.append((f"{tp}, {ts}", norm(c), 1))
    itens = list({(a, b): (a, b, n) for a, b, n in itens}.values())
    rng = random.Random(20261119)
    sel = rng.sample(itens, 1000)
    with open(DIR / "gabarito_indice.jsonl", "w", encoding="utf-8") as f:
        for a, b, n in sel:
            f.write(json.dumps({"texto": a, "codigo": b, "nivel_indice": n}, ensure_ascii=False) + "\n")
    print(f"itens elegíveis do índice: {len(itens)}; sorteados 1000 ({Counter(n for *_, n in sel)})")


def gabarito_ddxplus(arv):
    out = []
    for nome, v in json.load(open(CONDICOES, encoding="utf-8")).items():
        cods = [norm(x) for x in re.split(r"[,;]", v.get("icd10-id", "")) if x.strip()]
        if len(cods) == 1 and arv.existe(cods[0]):
            out.append({"texto": nome, "codigo": cods[0]})
    return out


def carregar_emb(rot):
    """Load the configured retrieval model and its tokenizer."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    cam, pool, pref, dt, maxlen, pad = MODELOS_EMB[rot]
    tok = AutoTokenizer.from_pretrained(cam, **({"padding_side": pad} if pad else {}))
    if dt == "bf16":
        mod = AutoModel.from_pretrained(cam, dtype=torch.bfloat16, device_map="auto").eval()
    else:
        mod = AutoModel.from_pretrained(cam, dtype=torch.float32).to(DISPOSITIVO).eval()
    return tok, mod


def embutir(tok, mod, rot, textos, consulta=False, lote=128):
    """Embed batches with the model-specific pooling and normalization rules."""
    import torch
    import torch.nn.functional as F
    cam, pool, pref, dt, maxlen, pad = MODELOS_EMB[rot]
    if consulta:
        textos = [pref + t for t in textos]
    ordem = sorted(range(len(textos)), key=lambda i: len(textos[i]))
    out = np.zeros((len(textos), mod.config.hidden_size), dtype=np.float16)
    dev = mod.get_input_embeddings().weight.device
    for s in range(0, len(ordem), lote):
        idx = ordem[s:s + lote]
        b = tok([textos[i] for i in idx], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad():
            h = mod(**b).last_hidden_state
        am = b["attention_mask"]
        if pool == "cls":
            e = h[:, 0]
        elif bool((am[:, -1] == 1).all()):
            e = h[:, -1]
        else:
            e = h[torch.arange(h.shape[0], device=h.device), am.sum(1).to(h.device) - 1]
        out[idx] = F.normalize(e.float(), p=2, dim=1).cpu().numpy().astype(np.float16)
    return out


def buscar(Et, Q, nomes, cods, excluir=None, k=K):
    """Top-k por cosseno (Et no GPU, float32). excluir[i] = texto normalizado a remover para a consulta i."""
    import torch
    res = []
    for s in range(0, len(Q), 256):
        q = torch.from_numpy(Q[s:s + 256]).to(Et.device).float()
        sc, ix = (q @ Et.T).topk(k + 40, dim=1)
        for j in range(q.shape[0]):
            lst = []
            for c, i in zip(sc[j].tolist(), ix[j].tolist()):
                if excluir is not None and norm_txt(nomes[i]) == excluir[s + j]:
                    continue
                lst.append({"nome": nomes[i], "codigo": cods[i], "cos": round(float(c), 4)})
                if len(lst) == k:
                    break
            res.append(lst)
    return res


def recall(lst_cands, golds):
    m = {}
    for k in (1, 5, 15):
        ex = [any(c["codigo"] == g for c in cs[:k]) for cs, g in zip(lst_cands, golds)]
        cat = [any(c["codigo"].replace(".", "")[:3] == g.replace(".", "")[:3] and "-" not in c["codigo"]
                   for c in cs[:k]) for cs, g in zip(lst_cands, golds)]
        m[f"exato@{k}"], m[f"categoria@{k}"] = float(np.mean(ex)), float(np.mean(cat))
    return m


def cmd_embeddings(rot):
    """Embute a base, o gabarito (índice + 49 do DDXPlus) e as consultas do piloto com o modelo `rot`;
    grava data/interno/hddx/emb_<rot>/ (base_emb_f16.npy, candidatos.jsonl, selecao.json)."""
    import torch
    arv = Arvore()
    d = DIR / f"emb_{rot}"
    d.mkdir(parents=True, exist_ok=True)
    nomes, cods = ler_base()
    t0 = time.time()
    if rot == "harrier27b":
        descarregar_ollama()
    tok, mod = carregar_emb(rot)
    print(f"{rot} carregado em {time.time() - t0:.0f}s; padding_side={tok.padding_side}", flush=True)
    lote = 64 if rot == "harrier27b" else 256
    if (d / "base_emb_f16.npy").exists():
        E = np.load(d / "base_emb_f16.npy")
    else:
        E = embutir(tok, mod, rot, nomes, lote=lote)
        np.save(d / "base_emb_f16.npy", E)
    print(f"  base {E.shape} {time.time() - t0:.0f}s", flush=True)
    gab = [json.loads(l) for l in open(DIR / "gabarito_indice.jsonl", encoding="utf-8")]
    gdx = gabarito_ddxplus(arv)
    piloto = list(dict.fromkeys(strings_unicas(ler_respostas()) + nomes_ddxplus()))
    Qg = embutir(tok, mod, rot, [g["texto"] for g in gab], consulta=True, lote=lote)
    Qd = embutir(tok, mod, rot, [g["texto"] for g in gdx], consulta=True, lote=lote)
    Qp = embutir(tok, mod, rot, piloto, consulta=True, lote=lote)
    Et = torch.from_numpy(E).to(DISPOSITIVO).float()
    rg = buscar(Et, Qg, nomes, cods, excluir=[norm_txt(g["texto"]) for g in gab])
    rd = buscar(Et, Qd, nomes, cods, excluir=[norm_txt(g["texto"]) for g in gdx])
    rp = buscar(Et, Qp, nomes, cods)
    sel = {"modelo": rot, "indice": recall(rg, [g["codigo"] for g in gab]), "n_indice": len(gab),
           "ddxplus": recall(rd, [g["codigo"] for g in gdx]), "n_ddxplus": len(gdx),
           "dim": int(E.shape[1]), "segundos": round(time.time() - t0)}
    json.dump(sel, open(d / "selecao.json", "w"), ensure_ascii=False, indent=1)
    with open(d / "candidatos.jsonl", "w", encoding="utf-8") as f:
        for t, cs in zip(piloto, rp):
            f.write(json.dumps({"texto": t, "candidatos": cs}, ensure_ascii=False) + "\n")
    with open(d / "gabarito_top15.jsonl", "w", encoding="utf-8") as f:
        for g, cs in zip(gab + gdx, rg + rd):
            f.write(json.dumps({**g, "top15": [c["codigo"] for c in cs]}, ensure_ascii=False) + "\n")
    print(json.dumps(sel, ensure_ascii=False), flush=True)


def cmd_selecionar():
    """Escolhe o modelo com maior exato@15 no índice (desempate: categoria@15, depois custo = dimensão)."""
    S = [json.load(open(p)) for p in sorted(DIR.glob("emb_*/selecao.json"))]
    S.sort(key=lambda s: (-round(s["indice"]["exato@15"], 3), -round(s["indice"]["categoria@15"], 3), s["dim"]))
    for s in S:
        print(s["modelo"], s["indice"], s["ddxplus"])
    (DIR / "modelo_embedding.txt").write_text(S[0]["modelo"] + "\n")
    print("escolhido:", S[0]["modelo"])


def modelo_escolhido():
    return (DIR / "modelo_embedding.txt").read_text().strip()


# ---------------------------------------------------------------- reordenação (Ollama)
def chamar_ollama(dx, cands):
    """Query the configured local judge using fixed inference settings."""
    import urllib.request
    user = USER_RR.format(dx=dx, cands="\n".join(f"{i + 1}. {c}" for i, c in enumerate(cands)))
    corpo = {"model": REORDENADOR, "stream": False, "format": "json",
             "messages": [{"role": "system", "content": SYSTEM_RR}, {"role": "user", "content": user}],
             "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 256}}
    req = urllib.request.Request(OLLAMA, data=json.dumps(corpo).encode(), headers={"Content-Type": "application/json"})
    for tent in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())["message"]["content"]
        except Exception as e:
            print(f"  erro Ollama ({tent + 1}/3): {e}", flush=True)
            time.sleep(10)
    return ""


def descarregar_ollama():
    """Libera a memória de GPU do Ollama (chamado com a trava em mãos, antes e depois do uso)."""
    import urllib.request
    try:
        ps = json.loads(urllib.request.urlopen("http://localhost:11434/api/ps", timeout=30).read())["models"]
        for m in ps:
            corpo = {"model": m["name"], "keep_alive": 0}
            urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate",
                                                          data=json.dumps(corpo).encode()), timeout=120).read()
            print(f"  Ollama: descarregado {m['name']}", flush=True)
    except Exception as e:
        print(f"  Ollama: falha ao descarregar ({e})", flush=True)


def casar(saida, cands):
    """Match a returned diagnosis name to the supplied ICD candidate list."""
    try:
        nome = json.loads(saida).get("icd_name")
    except Exception:
        return None, "json_invalido"
    if not isinstance(nome, str):
        return None, "json_sem_icd_name"
    if nome in cands:
        return nome, "exato"
    f = lambda s: re.sub(r"\s+", " ", s).strip().casefold()
    for c in cands:
        if f(c) == f(nome):
            return c, "sem_maiusculas"
    return None, "fora_da_lista"


def ler_cache():
    p = DIR / "mapeamento.jsonl"
    return {d["texto"]: d for d in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def cmd_reordenar(casos_n=None):
    """Select an ICD candidate for each diagnosis and persist the mapping cache."""
    rot = modelo_escolhido()
    cand = {d["texto"]: d["candidatos"] for d in map(json.loads, open(DIR / f"emb_{rot}/candidatos.jsonl", encoding="utf-8"))}
    R = ler_respostas()
    casos = None
    if casos_n:
        casos = {c["case_id"] for c in ler_corpus()[:casos_n]}
    alvo = strings_unicas(R, casos) + nomes_ddxplus()
    cache = ler_cache()
    faltam = [t for t in dict.fromkeys(alvo) if t not in cache]
    print(f"strings alvo {len(set(alvo))}; já em cache {len(set(alvo)) - len(faltam)}; a reordenar {len(faltam)}", flush=True)
    t0 = time.time()
    with open(DIR / "mapeamento.jsonl", "a", encoding="utf-8") as f:
        for i, t in enumerate(faltam):
            cs = cand[t]
            nomes = [c["nome"] for c in cs]
            saida = chamar_ollama(t, nomes)
            nome, st = casar(saida, nomes)
            cod = next(c["codigo"] for c in cs if c["nome"] == nome) if nome else None
            f.write(json.dumps({"texto": t, "modelo_embedding": rot, "saida": saida, "nome": nome, "codigo": cod, "status": st,
                                "top1_nome": cs[0]["nome"], "top1_codigo": cs[0]["codigo"]},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(faltam)} {time.time() - t0:.0f}s {t!r} → {nome!r} {cod}", flush=True)
    descarregar_ollama()
    print(f"fim {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 49 patologias do DDXPlus
def cmd_patologias():
    """Map the DDXPlus reference pathologies to ICD codes."""
    arv = Arvore()
    cond = json.load(open(CONDICOES, encoding="utf-8"))
    cache = ler_cache()
    # revisão semântica: códigos que existem no CM mas cujo título CM não corresponde bem ao nome DDXPlus
    nota_sem = {
        "Anaphylaxis": "T78.0 no CM = choque anafilático por reação adversa a ALIMENTO; anafilaxia sem causa = T78.2",
        "Panic attack": "F41 = outros transtornos ansiosos (categoria); transtorno de pânico = F41.0",
        "Stable angina": "I20.9 = angina pectoris não especificada; CM tem I20.8/I25.11- para angina estável",
        "HIV (initial infection)": "B20 = doença pelo HIV; infecção aguda/inicial não tem código próprio no CM",
        "SLE": "release_conditions dá M32 (LES); o artigo mostra SLE (M34) na Tab. 8 (M34 = esclerose sistêmica)",
        "Spontaneous rib fracture": "S22.9 no CM = fratura do tórax ósseo, parte não especificada (exige 7º caractere); "
                                    "fratura patológica/espontânea seria M84.48-",
    }
    with open(DIR / "ddxplus_icd10cm.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patologia", "icd10_id_ddxplus", "codigo_icd10cm", "titulo_icd10cm", "origem",
                    "codigo_pipeline", "nome_pipeline", "revisar", "nota"])
        for nome, v in cond.items():
            bruto = v.get("icd10-id", "")
            cods = [norm(x) for x in re.split(r"[,;]", bruto) if x.strip()]
            m = cache.get(nome, {})
            pc, pn = m.get("codigo"), m.get("nome")
            if len(cods) == 1 and arv.existe(cods[0]):
                cod, origem = cods[0], "icd10-id"
                revisar = nome in nota_sem
                nota = nota_sem.get(nome, "")
            else:
                cod, origem, revisar = pc, "pipeline", True
                nota = (f"icd10-id '{bruto}' " + ("ambíguo (mais de um código)" if len(cods) > 1 else "não existe no CM")
                        + "; usado o código do pipeline")
            if pc and cod and pc != cod and origem == "icd10-id":
                nota = (nota + "; " if nota else "") + f"pipeline discorda ({pc})"
            titulo = arv.codigos.get(cod) or (arv.secoes.get(cod, (0, 0, 0, ""))[3] if cod else "")
            w.writerow([nome, bruto, cod, titulo, origem, pc, pn, "sim" if revisar else "não", nota])
    print(open(DIR / "ddxplus_icd10cm.csv", encoding="utf-8").read())


def ler_patologias():
    return {r["patologia"]: r["codigo_icd10cm"] for r in csv.DictReader(open(DIR / "ddxplus_icd10cm.csv", encoding="utf-8"))}


# ---------------------------------------------------------------- planilha de validação
def cmd_validacao():
    """Prepare or summarize the code-mapping validation records."""
    R = ler_respostas()
    cache = ler_cache()
    cand = {d["texto"]: d["candidatos"] for d in
            map(json.loads, open(DIR / f"emb_{modelo_escolhido()}/candidatos.jsonl", encoding="utf-8"))}
    por_modelo = defaultdict(set)
    for (m, c, v, rep), dx in R.items():
        for d in dx or []:
            if tem_letra(d):
                por_modelo[m].add(d)
    rng = random.Random(20261119)
    modelos = sorted(por_modelo)
    cotas = {m: 101 // len(modelos) + (i < 101 % len(modelos)) for i, m in enumerate(modelos)}
    escolhidas, usadas = [], set()
    for m in modelos:
        pool = sorted(por_modelo[m] - usadas)
        sel = rng.sample(pool, cotas[m])
        usadas |= set(sel)
        escolhidas += [(m, s) for s in sel]
    rng.shuffle(escolhidas)
    with open(DIR / "validacao_mapeamento.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "diagnostico", "codigo_icd10cm_humano", "comentario"])
        for i, (m, s) in enumerate(escolhidas, 1):
            w.writerow([f"V{i:03d}", s, "", ""])
    with open(DIR / "validacao_mapeamento_chave.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "diagnostico", "modelo_sorteio", "codigo_pipeline", "nome_pipeline", "status",
                    "top1_codigo"] + [f"cand{j}" for j in range(1, K + 1)])
        for i, (m, s) in enumerate(escolhidas, 1):
            mp = cache.get(s, {})
            w.writerow([f"V{i:03d}", s, m, mp.get("codigo"), mp.get("nome"), mp.get("status"), mp.get("top1_codigo")]
                       + [f"{c['codigo']} | {c['nome']}" for c in cand[s]])
    print(f"validação: {len(escolhidas)} strings; cotas {cotas}")


# ---------------------------------------------------------------- análise
def boot_media(vals, B=5000, seed=0):
    v = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return float(v.mean()), (float(lo), float(hi)), float(p)


def referencias(corpus, pat):
    """Construct the reference differential code sets for the selected DDXPlus cases."""
    L = list(csv.reader(open(TEST_CSV, encoding="utf-8")))
    cab = L[0]
    ref = {}
    fora_top5 = []
    for c in corpus:
        row = dict(zip(cab, L[c["fonte"]["linha_test_csv"] + 1]))
        assert row["PATHOLOGY"] == c["patologia"], c["case_id"]
        dd = sorted(ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"]), key=lambda x: -x[1])
        top5 = [n for n, _ in dd[:5]]
        if c["patologia"] not in top5:
            fora_top5.append(c["case_id"])
        ref[c["case_id"]] = {"top5": [pat[n] for n in top5], "patologia": [pat[c["patologia"]]],
                             "inteiro": [pat[n] for n, _ in dd], "n_ddx": len(dd)}
    return ref, fora_top5


def cmd_analisar(casos_n=None):
    """Aggregate cached predictions into the reported scores and paired contrasts."""
    arv = Arvore()
    corpus = ler_corpus()
    if casos_n:
        corpus = corpus[:casos_n]
    casos = [c["case_id"] for c in corpus]
    com_L = {c["case_id"] for c in corpus if c.get("pares_Llinha")}
    gold = {c["case_id"]: c["patologia"] for c in corpus}
    pat = ler_patologias()
    ref, fora_top5 = referencias(corpus, pat)
    cache = ler_cache()
    R = {k: v for k, v in ler_respostas().items() if k[1] in set(casos)}
    J = {(d["dx"], d["label"]): d["veredito"] for d in map(json.loads, open(JUIZ, encoding="utf-8"))}
    out = []
    o = out.append

    ok, linhas = cmd_testes(arv, saida=lambda s: None)
    o("HDF1 do H-DDx reimplementado (ICD-10-CM FY2026; harrier-oss-v1-27b + Olmo-3.1-32B) — piloto, EXPLORATÓRIO")
    o(f"casos: {len(casos)} ({len(com_L)} com L′); respostas: {len(R)}")
    o("")
    o("Conferência com os exemplos do artigo:")
    out.extend(linhas)
    o(f"  obrigatórios: {'TODOS OK' if ok else 'FALHA'}")
    o("")

    o("Seleção do modelo de embedding (gabarito automático: 1.000 termos do índice alfabético, semente 20261119,")
    o("sem a entrada de texto idêntico; e 48 nomes do DDXPlus com icd10-id existente no CM) — recall da busca:")
    o(f"  {'modelo':12} {'dim':>5} | índice exato @1/@5/@15 | índice categoria @1/@5/@15 | DDXPlus exato @15, categoria @15")
    for sp in sorted(DIR.glob("emb_*/selecao.json")):
        sl = json.load(open(sp))
        a, b = sl["indice"], sl["ddxplus"]
        o(f"  {sl['modelo']:12} {sl['dim']:>5} | {a['exato@1']:.3f} {a['exato@5']:.3f} {a['exato@15']:.3f} | "
          f"{a['categoria@1']:.3f} {a['categoria@5']:.3f} {a['categoria@15']:.3f} | {b['exato@15']:.3f}, {b['categoria@15']:.3f}")
    o(f"  escolhido (maior exato@15 no índice): {modelo_escolhido()}")
    o("")

    # mapeamento de cada resposta
    sem_json = sum(v is None for v in R.values())
    st_cont = Counter()
    nao_map_str = set()
    prev = {}
    for k, dx in R.items():
        cods = []
        for d in dx or []:
            m = cache.get(d) if tem_letra(d) else None
            if m and m["codigo"]:
                cods.append(m["codigo"])
            else:
                nao_map_str.add(d)
        prev[k] = cods
    vazias = sum(1 for k in R if not prev[k])
    strs = strings_unicas(R)
    for s in strs:
        st_cont[cache[s]["status"] if s in cache else "sem_cache"] += 1
    cods_map = [cache[s]["codigo"] for s in strs if s in cache and cache[s]["codigo"]]
    caps = Counter(arv.nivel(c, "cap") for c in cods_map)
    o("Mapeamento texto → ICD-10-CM (sem ouro humano; só descritivo):")
    o(f"  strings únicas de diagnóstico (top-5, strip): {len(strs)} (+ {sum(1 for d in set(d for v in R.values() for d in v or []) if not tem_letra(d))} sem letras, não mapeadas)")
    o(f"  status do reordenador: {dict(st_cont)}")
    nm = sum(v for s, v in st_cont.items() if s != "exato" and s != "sem_maiusculas")
    o(f"  não mapeadas: {nm} ({100 * nm / max(1, len(strs)):.1f}%); códigos distintos: {len(set(cods_map))}")
    top1 = sum(1 for s in strs if s in cache and cache[s]["codigo"] == cache[s]["top1_codigo"])
    o(f"  reordenador escolheu o top-1 da busca: {top1}/{len(strs)} ({100 * top1 / max(1, len(strs)):.1f}%)")
    tipos = Counter("capitulo" if c in arv.cap_faixas else "secao" if "-" in c or (c in arv.secoes and c not in arv.codigos)
                    else f"codigo_{len(c.replace('.', ''))}car" for c in cods_map)
    o(f"  nível dos códigos escolhidos: {dict(sorted(tipos.items()))}")
    o("  distribuição por capítulo (strings): " + "; ".join(f"{c} {n}" for c, n in sorted(caps.items(), key=str)))
    o(f"  respostas sem JSON: {sem_json}; respostas com Ĉ vazio (sem JSON ou nada mapeado): {vazias}")
    o(f"  casos cuja patologia final NÃO está no top-5 do DDx de referência: {len(fora_top5)} {fora_top5}")
    o("")

    def F1s(refkey, nivel=None):
        """Compute hierarchical F1 summaries for the requested reference and prediction sets."""
        res = {}
        for k, cods in prev.items():
            rc = ref[k[1]][refkey]
            if nivel:
                C = {x for x in (arv.nivel(c, nivel) for c in rc) if x}
                Ch = {x for x in (arv.nivel(c, nivel) for c in cods) if x}
            else:
                C, Ch = aumentar(arv, rc), aumentar(arv, cods)
            res[k] = prf(C, Ch)
        return res

    principal = F1s("top5")
    modelos = sorted({k[0] for k in R})

    def tabela(res, titulo):
        """Format score summaries in a table grouped by model and variant."""
        o(titulo)
        o(f"  {'modelo':14} " + "  ".join(f"{v:>17}" for v in VERSOES))
        for m in modelos:
            cel = []
            for v in VERSOES:
                xs = [res[k] for k in res if k[0] == m and k[2] == v]
                if not xs:
                    cel.append(f"{'—':>17}"); continue
                hp, hr = np.mean([x[0] for x in xs]), np.mean([x[1] for x in xs])
                h = 2 * hp * hr / (hp + hr) if hp + hr else 0
                cel.append(f"{h:.3f} ({hp:.2f}/{hr:.2f})")
            o(f"  {m:14} " + "  ".join(cel))
        o("")

    tabela(principal, "HDF1 (HDP/HDR) por modelo × versão — referência = top-5 do DDx do DDXPlus [PRINCIPAL]")
    for nv, rot in (("cap", "capítulo"), ("sec", "seção"), ("cat", "categoria")):
        tabela(F1s("top5", nv), f"HDF1 por nível: {rot} (códigos truncados) — referência top-5")
    sens_a, sens_b = F1s("patologia"), F1s("inteiro")
    tabela(sens_a, "Sensibilidade (a): referência = só a patologia final")
    tabela(sens_b, "Sensibilidade (b): referência = DDx inteiro do DDXPlus")

    # contrastes pareados
    COMP = [("M − O", "O", "M", None), ("Llinha − O", "O", "Llinha", com_L), ("Mr − O", "O", "Mr", com_L),
            ("Mr − Llinha", "Llinha", "Mr", com_L), ("AO − O", "O", "AO", None),
            ("AM − AO", "AO", "AM", None), ("AMr − ALlinha", "ALlinha", "AMr", com_L)]

    def contraste(res, m, B, X, filtro, nboot=5000, seed=0):
        """Estimate a paired variant difference and its uncertainty."""
        dif = defaultdict(list)
        for c in casos:
            if filtro is not None and c not in filtro:
                continue
            for r in (1, 2, 3):
                kb, kx = (m, c, B, r), (m, c, X, r)
                if kb in res and kx in res:
                    dif[c].append(res[kx][2] - res[kb][2])
        if not dif:
            return None
        return boot_media([np.mean(v) for v in dif.values()], B=nboot, seed=seed), len(dif)

    def bloco_contrastes(res, titulo):
        """Report a family of related contrasts without changing their sampling unit."""
        o(titulo)
        for m in modelos:
            o(f"  {m}")
            for B in ("O", "AO"):
                ru = [abs(res[(m, c, B, r)][2] - res[(m, c, B, s)][2]) for c in casos for r, s in ((1, 2), (1, 3), (2, 3))
                      if (m, c, B, r) in res and (m, c, B, s) in res]
                mu = [res[(m, c, B, r)][2] != res[(m, c, B, s)][2] for c in casos for r, s in ((1, 2), (1, 3), (2, 3))
                      if (m, c, B, r) in res and (m, c, B, s) in res]
                if ru:
                    o(f"    ruído {B}_r×{B}_s: |ΔF1| médio {np.mean(ru):.3f}; F1 muda em {100 * np.mean(mu):.1f}% (n={len(ru)})")
            for rot, B, X, filtro in COMP:
                r_ = contraste(res, m, B, X, filtro)
                if r_ is None:
                    continue
                (est, (lo, hi), p), n = r_
                absd = [abs(res[(m, c, X, r)][2] - res[(m, c, B, r)][2]) for c in casos for r in (1, 2, 3)
                        if (filtro is None or c in filtro) and (m, c, B, r) in res and (m, c, X, r) in res]
                o(f"    {rot:14} ΔF1 = {est:+.3f} IC95% [{lo:+.3f}, {hi:+.3f}] (casos={n}; |ΔF1| médio {np.mean(absd):.3f})")
        o("")

    bloco_contrastes(principal, "Contrastes pareados do F1 por resposta (média por caso; IC 95% bootstrap de casos, semente 0)")
    bloco_contrastes(sens_a, "Contrastes — sensibilidade (a) só a patologia final")

    # testes primários
    if not casos_n:
        with open(RAIZ / "data/interno/testes_hddx.jsonl", "w", encoding="utf-8") as f:
            for m in modelos:
                for rot, B, X, filtro in (("Mr − Llinha", "Llinha", "Mr", com_L), ("AO − O", "O", "AO", None)):
                    (est, ic, p), n = contraste(principal, m, B, X, filtro, nboot=20000, seed=0)
                    f.write(json.dumps({"teste": f"hddx F1 {rot} {m}", "estimativa": est, "ic": list(ic), "p": p,
                                        "n_casos": n}, ensure_ascii=False) + "\n")
        o("Testes primários (data/interno/testes_hddx.jsonl; 20000 reamostras, p bootstrap bilateral):")
        for l in open(RAIZ / "data/interno/testes_hddx.jsonl", encoding="utf-8"):
            d = json.loads(l)
            o(f"  {d['teste']:38} {d['estimativa']:+.4f} IC95% [{d['ic'][0]:+.4f}, {d['ic'][1]:+.4f}] p={d['p']:.4f}")
        o("")

    # correlação com o juiz
    o("F1 por resposta × acerto Top-5 do juiz Olmo (juiz_olmo.jsonl, parser com o bug conhecido do §11):")
    for m in modelos + ["todos"]:
        xs, ys, falt = [], [], 0
        for k, dx in R.items():
            if m != "todos" and k[0] != m:
                continue
            pares = [(d, gold[k[1]]) for d in (dx or [])]
            if any(p not in J for p in pares):
                falt += 1; continue
            xs.append(principal[k][2]); ys.append(float(any(J[p] == "y" for p in pares)))
        xs, ys = np.array(xs), np.array(ys)
        r = np.corrcoef(xs, ys)[0, 1] if ys.std() > 0 and xs.std() > 0 else float("nan")
        ra = np.corrcoef(np.array([sens_a[k][2] for k in R if (m == "todos" or k[0] == m) and all((d, gold[k[1]]) in J for d in (R[k] or []))]), ys)[0, 1] if ys.std() > 0 else float("nan")
        o(f"  {m:14} n={len(xs)} r(F1 top5, acerto)={r:+.3f}; r(F1 só patologia, acerto)={ra:+.3f}; "
          f"F1 médio acerto=1: {xs[ys == 1].mean():.3f} / acerto=0: {xs[ys == 0].mean():.3f}; acerto {100 * ys.mean():.1f}%"
          + (f"; sem juiz {falt}" if falt else ""))
    o("")
    txt = "\n".join(out)
    print(txt)
    if not casos_n:
        (RAIZ / "data/interno/resumo_hddx.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--casos") + 1]) if "--casos" in sys.argv else None
    {"base": cmd_base, "testes": lambda: cmd_testes(), "gabarito": cmd_gabarito, "selecionar": cmd_selecionar,
     "embeddings": lambda: cmd_embeddings(sys.argv[2]),
     "reordenar": lambda: cmd_reordenar(n), "patologias": cmd_patologias, "validacao": cmd_validacao,
     "analisar": lambda: cmd_analisar(n)}[cmd]()
