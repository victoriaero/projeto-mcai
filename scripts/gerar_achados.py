"""Braço 2b: a mesma evidência dos casos, em formato de lista de achados (sem perguntas).

Uso:
  python3 -I scripts/gerar_achados.py congelar
      -> data/dicionario/achados_v1.csv (só frases aceitas pelos dois verificadores; a rodada 2
         substitui as linhas revisadas)
  python3 -I scripts/gerar_achados.py aplicar <corpus_controle.jsonl> <saida.jsonl>
      -> cópia do corpus com texto_achados_O, texto_achados_M, texto_achados_Llinha, texto_achados_Mr

Cada par pergunta/resposta vira uma linha "- <achado>":
  resposta "Yes" -> achado_*_sim; "No" -> achado_*_nao (quando existe); outro valor -> achado_*_valor
  com {valor} trocado pelo texto exato da resposta.
A variante (O, M, L′, M restrito) é escolhida pela pergunta que aparece na versão correspondente do
caso; a pergunta precisa coincidir com a da entrada da rodada (pergunta_M, pergunta_Llinha,
pergunta_M_restrito). Verificações: mesmo número de linhas nas quatro versões; só mudam linhas de
perguntas com pares; a versão de achados muda exatamente nas mesmas linhas que a de perguntas.
"""
import csv, hashlib, json, sys

R = "data/anotacao/rodada_achados"
SAIDA = "data/dicionario/achados_v1.csv"
COLS = ["achado_O_sim", "achado_O_nao", "achado_O_valor", "achado_M_sim", "achado_M_nao", "achado_M_valor",
        "achado_Llinha_sim", "achado_Llinha_nao", "achado_Llinha_valor", "achado_Mr_sim", "achado_Mr_nao",
        "achado_Mr_valor"]


def ler(p):
    return {r["evidence_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}


def congelar():
    """Freeze proposals accepted by both verifiers and record dictionary provenance."""
    ent = ler(f"{R}/entrada.csv")
    p1, p2 = ler(f"{R}/propostas.csv"), ler(f"{R}/propostas_r2.csv")
    v1 = {k: ler(f"{R}/verificador_{k}/veredictos.csv") for k in "AB"}
    v2 = {k: ler(f"{R}/verificador_{k}/veredictos_r2.csv") for k in "AB"}
    out = []
    for e in ent:
        if e in p2:
            r, ok = p2[e], all(v2[k][e]["veredicto"] == "aceito" for k in "AB")
            rodada = 2
        else:
            r, ok = p1[e], all(v1[k][e]["veredicto"] == "aceito" for k in "AB")
            rodada = 1
        assert ok, f"{e} sem aceite unânime"
        out.append({"evidence_id": e, "pergunta_O": ent[e]["pergunta_O"], "data_type": ent[e]["data_type"],
                    "pergunta_M": ent[e]["pergunta_M"], "pergunta_Llinha": ent[e]["pergunta_Llinha"],
                    "pergunta_M_restrito": ent[e]["pergunta_M_restrito"], "pares": ent[e]["pares"],
                    **{c: r[c] for c in COLS}, "ajuste_de_forma": r["ajuste_de_forma"], "rodada": rodada})
    with open(SAIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(len(out), "frases; MD5", hashlib.md5(open(SAIDA, "rb").read()).hexdigest())


def achado(r, var, resp):
    """Select the finding template for an evidence value and language variant."""
    if var == "Mr" and not any(r[f"achado_Mr_{t}"] for t in ("sim", "nao", "valor")):
        var = "M"  # M restrito igual a M nesta pergunta
    sim, nao, val = (r[f"achado_{var}_{t}"] for t in ("sim", "nao", "valor"))
    if resp == "Yes" and sim:
        return sim
    if resp == "No" and nao:
        return nao
    assert val and val.count("{valor}") == 1, (r["evidence_id"], var, resp)
    return val.replace("{valor}", resp)


def aplicar(entrada, saida):
    """Apply the frozen lexical or findings transformations to each corpus case."""
    tab = {r["pergunta_O"]: r for r in csv.DictReader(open(SAIDA, encoding="utf-8"))}
    esperado = {"M": "pergunta_M", "Llinha": "pergunta_Llinha", "Mr": "pergunta_M_restrito"}
    campos = {"O": "texto_O", "M": "texto_M", "Llinha": "texto_Llinha", "Mr": "texto_M_restrito"}
    with open(saida, "w", encoding="utf-8") as f:
        for l in open(entrada, encoding="utf-8"):
            caso = json.loads(l)
            lo = caso["texto_O"].split("\n")
            assert lo[0].startswith("Age: ") and lo[1].startswith("Sex: ") and lo[2] == ""
            res = {}
            for v, campo in campos.items():
                lv = caso[campo].split("\n")
                assert len(lv) == len(lo) and lv[:3] == lo[:3]
                linhas, mudou_q = lo[:3] + ["Findings:"], []
                for i in range(3, len(lo), 2):
                    assert lo[i].startswith("Q: ") and lo[i + 1].startswith("A: ") and lv[i + 1] == lo[i + 1]
                    r = tab[lo[i][3:]]
                    if lv[i] == lo[i]:
                        var = "O"
                    else:
                        var = v
                        exp = r[esperado[v]]
                        if exp == "(igual a pergunta_M)":
                            exp = r["pergunta_M"]
                        assert lv[i][3:] == exp, (caso["case_id"], v, lv[i])
                    mudou_q.append(var != "O")
                    linhas.append("- " + achado(r, var, lo[i + 1][3:]))
                res[v] = (linhas, mudou_q)
            base = res["O"][0]
            for v, (linhas, mudou_q) in res.items():
                mudou_a = [a != b for a, b in zip(base[4:], linhas[4:])]
                assert mudou_a == mudou_q, (caso["case_id"], v)  # achados mudam exatamente onde as perguntas mudam
                caso[f"texto_achados_{v}"] = "\n".join(linhas)
            caso["achados"] = "v1"
            f.write(json.dumps(caso, ensure_ascii=False) + "\n")
    print("MD5", hashlib.md5(open(saida, "rb").read()).hexdigest())


if __name__ == "__main__":
    if sys.argv[1] == "congelar":
        congelar()
    else:
        aplicar(sys.argv[2], sys.argv[3])
