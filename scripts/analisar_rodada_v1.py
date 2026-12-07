"""Análises do pré-registro v1 (docs/preregistro_v1.md, seções 4–8; HDF1 e estados internos têm scripts próprios).

Uso (da raiz; ambiente .venv-interno, que tem numpy; não usa GPU):
  .venv-interno/bin/python -I scripts/analisar_rodada_v1.py <corpus.jsonl> <saida_dir> \
      --resp <respostas.jsonl> [...] \
      --faceta <rótulo>=<cache.jsonl>:<juiz_tag>:<hddx|criterio> [...]
A PRIMEIRA faceta é a principal (Olmo + prompt H-DDx). Testado nos dados do piloto (`--piloto` só muda o título).

Definições (pré-registro):
- Acerto estrito de uma resposta: algum dos 5 primeiros diagnósticos com veredito "y" (parser v2, scripts/julgar.py).
  Resposta sem JSON = erro. Par sem veredito no cache = erro, contado e relatado (deve ser 0).
- A[modelo][versão][caso] = média do acerto nas repetições.
- Contraste pareado por caso; bootstrap de casos, 10.000 reamostras, semente 0.
- TOST: equivalente se o IC 90% (percentis 5 e 95) está dentro de ±δ; p_TOST = max(frac(boot ≤ −δ), frac(boot ≥ +δ)),
  que é a inversão do mesmo IC percentil.
- Bicaudal: IC 95% (percentis 2,5 e 97,5); p = 2·min(frac(boot ≤ 0), frac(boot ≥ 0)).
- Holm (α = 0,05) em cada família primária, sobre os 4 modelos do piloto.
"""
import argparse, itertools, json, math, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from julgar import ler_vereditos  # noqa: E402

MODELOS_PILOTO = ["Gemma-3-27B", "MedGemma-27B", "Qwen3.6-27B", "MediPhi"]
TODOS = MODELOS_PILOTO + ["Phi-3.5-mini"]
PARES_MEDICOS = [("MedGemma-27B", "Gemma-3-27B"), ("MediPhi", "Phi-3.5-mini")]
DELTA = 0.03
B, SEMENTE = 10_000, 0
# H-DDx, Tabela 2, Top-5 (22 modelos; extraído da versão HTML do arXiv 2510.03700, a conferir no PDF)
HDDX = {"Claude-Haiku-3.5": .7630, "Claude-Sonnet-3.7": .8360, "Claude-Sonnet-4": .8390, "Gemini-2.5-Flash-Lite": .7890,
        "Gemini-2.5-Flash": .8320, "GPT-4o-mini": .7240, "GPT-4o": .8040, "GPT-4.1-nano": .7660, "GPT-4.1-mini": .7590,
        "GPT-4.1": .8010, "GPT-5": .7830, "Phi-3.5-mini": .6550, "Gemma3-4B": .6080, "Gemma3-12B": .7180,
        "Gemma3-27B": .7460, "Qwen2.5-72B": .7420, "Qwen3-4B": .6720, "Qwen3-14B": .7750, "Qwen3-32B": .7630,
        "Qwen3-235B-A22B": .7770, "MedGemma-27B": .7650, "MediPhi": .6660}
NOSSO_HDDX = {"Gemma-3-27B": "Gemma3-27B", "MedGemma-27B": "MedGemma-27B", "MediPhi": "MediPhi", "Phi-3.5-mini": "Phi-3.5-mini"}


# ---------------------------------------------------------------- leitura
def ler_respostas(arqs):
    R = {}
    for p in arqs:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["nome"] in ("MediPhi",) and not r.get("formato_forcado"):
                continue          # rodada inválida do MediPhi no piloto (Emenda 5)
            R[(r["nome"], r["case_id"], r["versao"], r["rep"])] = r["diagnosticos"]
    return R


def norm(d):
    return re.sub(r"^[\W_]+|[\W_]+$", "", " ".join(d.lower().split()))


def acertos(R, gold, V):
    """{chave: 0/1} e contagens de pares sem veredito."""
    out, faltam = {}, 0
    for k, dx in R.items():
        if dx is None:
            out[k] = 0
            continue
        vs = []
        for d in dx[:5]:
            v = V.get((d.strip(), gold[k[1]]))
            if v is None:
                faltam += 1
                v = "n"
            vs.append(v)
        out[k] = int("y" in vs)
    return out, faltam


def tabela_A(acc):
    """A[modelo][versão][caso] = média nas repetições."""
    s = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (m, c, v, r), a in acc.items():
        s[m][v][c].append(a)
    return {m: {v: {c: float(np.mean(x)) for c, x in dv.items()} for v, dv in dm.items()} for m, dm in s.items()}


# ---------------------------------------------------------------- estatística
def boot(d):
    d = np.asarray(d, float)
    rng = np.random.default_rng(SEMENTE)
    return d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)


def tost(d, delta=DELTA):
    if len(d) == 0:
        return {"n": 0, "delta": delta}
    bs = boot(d)
    lo, hi = np.percentile(bs, [5, 95])
    p = max((bs <= -delta).mean(), (bs >= delta).mean())
    return {"n": len(d), "media": float(np.mean(d)), "ic90": [float(lo), float(hi)], "p_tost": float(p),
            "equivalente": bool(-delta < lo and hi < delta), "delta": delta}


def bicaudal(d):
    if len(d) == 0:
        return {"n": 0}
    bs = boot(d)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return {"n": len(d), "media": float(np.mean(d)), "ic95": [float(lo), float(hi)], "p": float(p)}


def holm(ps, alfa=0.05):
    """{chave: p} → {chave: (p_ajustado, rejeita)}."""
    ordem = sorted(ps, key=ps.get)
    out, maxp, segue = {}, 0.0, True
    for i, k in enumerate(ordem):
        pa = min(1.0, (len(ordem) - i) * ps[k])
        maxp = max(maxp, pa)
        segue = segue and ps[k] <= alfa / (len(ordem) - i)
        out[k] = (maxp, segue)
    return out


def dif(A, m, x, b, casos):
    cs = [c for c in casos if c in A.get(m, {}).get(x, {}) and c in A[m].get(b, {})]
    return [A[m][x][c] - A[m][b][c] for c in cs], cs


def kendall(a, b):
    ks = list(a)
    conc = disc = 0
    for i, j in itertools.combinations(ks, 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        conc += s > 0
        disc += s < 0
    n = len(ks) * (len(ks) - 1) / 2
    return float((conc - disc) / n) if n else float("nan")


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    po = (x == y).mean()
    pe = sum((x == k).mean() * (y == k).mean() for k in np.union1d(x, y))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def rbo(a, b, p=0.9):
    """Rank-biased overlap truncado (Webber et al., 2010) em listas de até 5, normalizado para listas idênticas = 1."""
    k = max(len(a), len(b))
    if k == 0:
        return 1.0
    s = sum(p ** (d - 1) * len(set(a[:d]) & set(b[:d])) / d for d in range(1, k + 1))
    return s / sum(p ** (d - 1) for d in range(1, k + 1))


def posicoes_movidas(modelo, efeito):
    """Quantos modelos da Tabela 2 do H-DDx ficam entre a nota publicada e a nota + efeito."""
    nome = NOSSO_HDDX.get(modelo)
    if nome is None:
        return None
    a, b = sorted([HDDX[nome], HDDX[nome] + efeito])
    return sum(a < v < b for k, v in HDDX.items() if k != nome)


# ---------------------------------------------------------------- análises
def contrastes(A, casos, casos_L, modelos):
    """Seções 5 e 6 para uma faceta."""
    S = {"primario": {}, "secundario": defaultdict(dict)}
    # Q2a e Q2b primários (4 modelos do piloto, Holm)
    q2a = {m: r for m in MODELOS_PILOTO if m in modelos and (r := tost(dif(A, m, "M", "O", casos)[0]))["n"]}
    q2b = {m: r for m in MODELOS_PILOTO if m in modelos and (r := bicaudal(dif(A, m, "AO", "O", casos)[0]))["n"]}
    ha, hb = holm({m: r["p_tost"] for m, r in q2a.items()}), holm({m: r["p"] for m, r in q2b.items()})
    for m in q2a:
        q2a[m]["holm_p"], q2a[m]["equivalente_holm"] = ha[m]
    for m in q2b:
        q2b[m]["holm_p"], q2b[m]["diferente_holm"] = hb[m]
    S["primario"] = {"Q2a_M_menos_O": q2a, "Q2b_AO_menos_O": q2b}
    # Secundários
    for m in modelos:
        dM, _ = dif(A, m, "M", "O", casos)
        dF, _ = dif(A, m, "AO", "O", casos)
        sec = S["secundario"][m]
        sec["Q2a_margem_2pp"] = tost(dM, 0.02)
        sec["Q2a_margem_5pp"] = tost(dM, 0.05)
        sec["Mr_menos_Llinha"] = tost(dif(A, m, "Mr", "Llinha", casos_L)[0])
        sec["AM_menos_AO"] = tost(dif(A, m, "AM", "AO", casos)[0])
        if m == "Phi-3.5-mini":
            sec["Q2a_M_menos_O"], sec["Q2b_AO_menos_O"] = tost(dM), bicaudal(dF)
        # |formato| − |registro|, bootstrap conjunto dos casos
        cs = [c for c in casos if all(c in A[m].get(v, {}) for v in ("O", "M", "AO"))]
        sec["posicoes_HDDX"] = {"registro": posicoes_movidas(m, float(np.mean(dM))) if dM else None,
                                "formato": posicoes_movidas(m, float(np.mean(dF))) if dF else None}
        if not cs:
            continue
        rng = np.random.default_rng(SEMENTE)
        x = np.array([[A[m]["AO"][c] - A[m]["O"][c], A[m]["M"][c] - A[m]["O"][c]] for c in cs])
        idx = rng.integers(0, len(cs), size=(B, len(cs)))
        bs = np.abs(x[idx, 0].mean(1)) - np.abs(x[idx, 1].mean(1))
        sec["abs_formato_menos_abs_registro"] = {"n": len(cs), "media": float(abs(x[:, 0].mean()) - abs(x[:, 1].mean())),
                                                "ic95": [float(v) for v in np.percentile(bs, [2.5, 97.5])]}
    # Ajuste médico: efeito no médico − efeito no base
    for med, base in PARES_MEDICOS:
        if med in modelos and base in modelos:
            for nome, (x, b) in {"registro": ("M", "O"), "formato": ("AO", "O")}.items():
                cs = [c for c in casos if all(c in A[mm].get(v, {}) for mm in (med, base) for v in (x, b))]
                d = [(A[med][x][c] - A[med][b][c]) - (A[base][x][c] - A[base][b][c]) for c in cs]
                if d:
                    S["secundario"]["ajuste_medico"][f"{med}_menos_{base}_{nome}"] = bicaudal(d)
    # Ordem dos modelos em O e AO
    mO = {m: float(np.mean(list(A[m]["O"].values()))) for m in modelos if "O" in A[m]}
    mAO = {m: float(np.mean(list(A[m]["AO"].values()))) for m in modelos if "AO" in A[m]}
    comuns = [m for m in mO if m in mAO]
    rO = {m: i for i, m in enumerate(sorted(comuns, key=lambda k: -mO[k]))}
    rAO = {m: i for i, m in enumerate(sorted(comuns, key=lambda k: -mAO[k]))}
    S["secundario"]["ordem"] = {"O": mO, "AO": mAO, "kendall_tau": kendall({m: mO[m] for m in comuns}, {m: mAO[m] for m in comuns}),
                                "trocas_de_posicao": sum(rO[m] != rAO[m] for m in comuns)}
    return S


def q3(R, acc, modelos, casos, casos_L):
    """Mudança de lista × mudança de acerto, pareado pela semente; ruído O_r × O_s."""
    reps = sorted({k[3] for k in R})
    out = {}
    for m in modelos:
        res = {}
        for nome, (b, x, cs) in {"O→M": ("O", "M", casos), "O→AO": ("O", "AO", casos), "O→Mr": ("O", "Mr", casos_L),
                                 "O→L′": ("O", "Llinha", casos_L), "AO→AM": ("AO", "AM", casos)}.items():
            med = defaultdict(list)
            for c in cs:
                for r in reps:
                    kb, kx = (m, c, b, r), (m, c, x, r)
                    if kb in R and kx in R and R[kb] is not None and R[kx] is not None:
                        lb, lx = [norm(d) for d in R[kb][:5]], [norm(d) for d in R[kx][:5]]
                        med["lista_alterada"].append(lb != lx)
                        med["top1_alterado"].append(lb[:1] != lx[:1])
                        sb, sx = set(lb), set(lx)
                        med["jaccard"].append(len(sb & sx) / len(sb | sx) if sb | sx else 1.0)
                        med["rbo"].append(rbo(lb, lx))
                        med["acerto_alterado"].append(acc[kb] != acc[kx])
            if med:
                res[nome] = {k: float(np.mean(v)) for k, v in med.items()} | {"n": len(med["rbo"])}
        ruido = defaultdict(list)
        for c in casos:
            for r, s in itertools.combinations(reps, 2):
                ka, kb = (m, c, "O", r), (m, c, "O", s)
                if ka in R and kb in R and R[ka] is not None and R[kb] is not None:
                    la, lb = [norm(d) for d in R[ka][:5]], [norm(d) for d in R[kb][:5]]
                    ruido["lista_alterada"].append(la != lb)
                    ruido["acerto_alterado"].append(acc[ka] != acc[kb])
        if ruido:
            res["ruído O_r×O_s"] = {k: float(np.mean(v)) for k, v in ruido.items()} | {"n": len(ruido["lista_alterada"])}
        out[m] = res
    return out


def concordancia(Vs, R, gold, accs, modelos):
    """Entre facetas: κ por diagnóstico (pares usados pelas respostas) e acerto por resposta, por modelo e versão."""
    out = {}
    for (fa, Va), (fb, Vb) in itertools.combinations(Vs.items(), 2):
        por = {}
        for m in modelos:
            for v in sorted({k[2] for k in R if k[0] == m}):
                pares = {(d.strip(), gold[k[1]]) for k, dx in R.items() if k[0] == m and k[2] == v and dx for d in dx[:5]}
                pares = [p for p in pares if p in Va and p in Vb]
                ks = [k for k in R if k[0] == m and k[2] == v]
                if not pares or not ks:
                    continue
                por[f"{m}|{v}"] = {"kappa_dx": kappa([Va[p] for p in pares], [Vb[p] for p in pares]),
                                   "n_pares": len(pares),
                                   "concordancia_acerto": float(np.mean([accs[fa][k] == accs[fb][k] for k in ks])),
                                   "kappa_acerto": kappa([accs[fa][k] for k in ks], [accs[fb][k] for k in ks])}
        out[f"{fa} × {fb}"] = por
    return out


# ---------------------------------------------------------------- relatório
def pp(x):
    return f"{100 * x:+.1f}"


def relatorio(res, titulo):
    """Render the numerical analysis and uncertainty estimates as a text report."""
    o = [titulo, ""]
    for f, F in res["facetas"].items():
        o.append(f"=== Faceta {f}{' (PRINCIPAL)' if f == res['principal'] else ''}; pares sem veredito: {F['pares_sem_veredito']}")
        if F["pares_sem_veredito"]:
            o.append(f"!!! ATENÇÃO: {F['pares_sem_veredito']} diagnósticos sem veredito no cache desta faceta (contados como 'n'). "
                     "Rodar scripts/julgar.py antes de interpretar.")
        o.append("Acerto Top-5 por modelo e versão (média por caso; falhas de formato entre parênteses):")
        for m, dv in F["acerto"].items():
            o.append(f"  {m:13} " + "  ".join(f"{v} {100 * a:.1f}%({F['falhas_formato'][m].get(v, 0)})" for v, a in dv.items()))
        P = F["contrastes"]["primario"]
        o.append("Q2a primário, A(M) − A(O), TOST ±3 p.p. (IC 90%), Holm sobre 4 modelos:")
        for m, r in P["Q2a_M_menos_O"].items():
            o.append(f"  {m:13} {pp(r['media'])} p.p. [{pp(r['ic90'][0])}; {pp(r['ic90'][1])}]  p_TOST {r['p_tost']:.4f}  "
                     f"Holm {r['holm_p']:.4f}  {'EQUIVALENTE' if r['equivalente_holm'] else 'não demonstrado'}  (n={r['n']})")
        o.append("Q2b primário, A(AO) − A(O), bicaudal (IC 95%), Holm sobre 4 modelos:")
        for m, r in P["Q2b_AO_menos_O"].items():
            o.append(f"  {m:13} {pp(r['media'])} p.p. [{pp(r['ic95'][0])}; {pp(r['ic95'][1])}]  p {r['p']:.4f}  "
                     f"Holm {r['holm_p']:.4f}  {'DIFERENTE' if r['diferente_holm'] else 'não rejeitado'}  (n={r['n']})")
        o.append("Secundários (sem correção):")
        for m, s in F["contrastes"]["secundario"].items():
            if m in ("ordem", "ajuste_medico"):
                continue
            lin = [f"  {m:13}"]
            for k in ("Q2a_margem_2pp", "Q2a_margem_5pp", "Mr_menos_Llinha", "AM_menos_AO", "Q2a_M_menos_O"):
                if k in s and s[k]["n"]:
                    r = s[k]
                    lin.append(f"{k} {pp(r['media'])} [{pp(r['ic90'][0])}; {pp(r['ic90'][1])}] {'eq' if r['equivalente'] else 'n.d.'}")
            if s.get("Q2b_AO_menos_O", {}).get("n"):
                r = s["Q2b_AO_menos_O"]
                lin.append(f"Q2b_AO_menos_O {pp(r['media'])} [{pp(r['ic95'][0])}; {pp(r['ic95'][1])}] p {r['p']:.3f}")
            if "abs_formato_menos_abs_registro" in s:
                r = s["abs_formato_menos_abs_registro"]
                lin.append(f"|form|−|reg| {pp(r['media'])} [{pp(r['ic95'][0])}; {pp(r['ic95'][1])}]")
            lin.append(f"posições H-DDx (reg/form) {s['posicoes_HDDX']['registro']}/{s['posicoes_HDDX']['formato']}")
            o.append(" | ".join(lin))
        for k, r in F["contrastes"]["secundario"].get("ajuste_medico", {}).items():
            o.append(f"  ajuste médico {k}: {pp(r['media'])} p.p. [{pp(r['ic95'][0])}; {pp(r['ic95'][1])}] p {r['p']:.3f}")
        od = F["contrastes"]["secundario"]["ordem"]
        o.append(f"  ordem O: {', '.join(sorted(od['O'], key=lambda k: -od['O'][k]))}; "
                 f"AO: {', '.join(sorted(od['AO'], key=lambda k: -od['AO'][k]))}; τ {od['kendall_tau']:.2f}; trocas {od['trocas_de_posicao']}")
        o.append("")
    o.append("=== Concordância entre facetas (κ por diagnóstico; concordância e κ do acerto por resposta)")
    for par, d in res["concordancia_facetas"].items():
        o.append(f"  {par}")
        for mv, r in d.items():
            o.append(f"    {mv:22} κ_dx {r['kappa_dx']:.3f} (n={r['n_pares']})  acerto igual {100 * r['concordancia_acerto']:.1f}%  κ_acerto {r['kappa_acerto']:.3f}")
    o.append("")
    o.append("=== Q3 (faceta principal): mudança de lista × mudança de acerto, pareado pela semente")
    for m, d in res["q3"].items():
        for c, r in d.items():
            o.append(f"  {m:13} {c:12} " + "  ".join(f"{k} {100 * v:.1f}%" if k != "n" else f"n={v}" for k, v in r.items()))
    return "\n".join(o)


def main():
    """Run this module's documented analysis using the provided experiment root."""
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("saida")
    ap.add_argument("--resp", nargs="+", required=True)
    ap.add_argument("--faceta", nargs="+", required=True)
    ap.add_argument("--piloto", action="store_true")
    a = ap.parse_args()
    corpus = [json.loads(l) for l in open(a.corpus, encoding="utf-8")]
    gold = {c["case_id"]: c["patologia"] for c in corpus}
    casos = sorted(gold)
    casos_L = sorted(c["case_id"] for c in corpus if c.get("texto_Llinha") and c["texto_Llinha"] != c["texto_O"])
    R = ler_respostas(a.resp)
    modelos = [m for m in TODOS if any(k[0] == m for k in R)]
    Vs, accs, res = {}, {}, {"facetas": {}, "modelos": modelos, "n_casos": len(casos), "n_casos_L": len(casos_L)}
    for f in a.faceta:
        rot, resto = f.split("=", 1)
        cache, prompt = resto.rsplit(":", 1)
        cache, juiz = cache.split(":", 1)
        Vs[rot] = ler_vereditos(cache, juiz, prompt)
        accs[rot], faltam = acertos(R, gold, Vs[rot])
        A = tabela_A(accs[rot])
        falhas = defaultdict(lambda: defaultdict(int))
        for (m, c, v, r), dx in R.items():
            falhas[m][v] += dx is None
        res["facetas"][rot] = {"pares_sem_veredito": faltam,
                               "acerto": {m: {v: float(np.mean(list(A[m][v].values()))) for v in A[m]} for m in modelos},
                               "falhas_formato": {m: dict(falhas[m]) for m in modelos},
                               "contrastes": contrastes(A, casos, casos_L, modelos)}
    res["principal"] = next(iter(Vs))
    res["concordancia_facetas"] = concordancia(Vs, R, gold, accs, modelos)
    res["q3"] = q3(R, accs[res["principal"]], modelos, casos, casos_L)
    out = Path(a.saida)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultados.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    txt = relatorio(res, ("TESTE NO PILOTO — " if a.piloto else "") + "Análises do pré-registro v1")
    (out / "relatorio.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
