"""Controle de perturbação no mesmo registro (L′) e versão M restrita, sobre um corpus já gerado.

Uso:
  python3 -I scripts/gerar_controle_Llinha.py congelar
      -> data/dicionario/controle_Llinha_v1.csv (paráfrases aceitas pelos dois verificadores)
  python3 -I scripts/gerar_controle_Llinha.py aplicar <corpus.jsonl> <saida.jsonl>
      -> cópia do corpus com texto_Llinha, texto_M_restrito e pares_Llinha

L′: o trecho L trocado por OUTRA expressão leiga documentada (HPO, sinônimo EXACT layperson).
M restrito: só os pares do dicionário que têm L′. De O para L′ e de O para M restrito mudam
exatamente os mesmos trechos; a diferença é só o registro do substituto (leigo × médico).
Em casos sem par com L′, as duas versões são iguais a O, e o campo pares_Llinha fica vazio.
O corpus de entrada não é alterado.
"""
import csv, hashlib, json, sys

R = "data/anotacao/rodada_Llinha"
CTRL = "data/dicionario/controle_Llinha_v1.csv"
DIC = "data/dicionario/dicionario_v1.csv"


def congelar():
    """Freeze proposals accepted by both verifiers and record dictionary provenance."""
    P = {r["proposta_id"]: r for r in csv.DictReader(open(f"{R}/propostas.csv", encoding="utf-8"))}
    A = {r["proposta_id"]: r["veredicto"] for r in csv.DictReader(open(f"{R}/verificador_A/veredictos.csv", encoding="utf-8"))}
    B = {r["proposta_id"]: r["veredicto"] for r in csv.DictReader(open(f"{R}/verificador_B/veredictos.csv", encoding="utf-8"))}
    ok = [P[k] for k in sorted(P) if A[k] == B[k] == "aceito"]
    campos = ["proposta_id", "par_id", "evidence_id", "trecho_L", "trecho_Llinha", "termo_documentado",
              "fonte", "ajuste_de_forma", "pergunta_original", "pergunta_Llinha"]
    with open(CTRL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore"); w.writeheader(); w.writerows(ok)
    print(len(ok), "paráfrases; MD5", hashlib.md5(open(CTRL, "rb").read()).hexdigest())


def aplicar(entrada, saida):
    """Apply the frozen lexical or findings transformations to each corpus case."""
    ctrl = list(csv.DictReader(open(CTRL, encoding="utf-8")))
    dic = {p["par_id"]: p for p in csv.DictReader(open(DIC, encoding="utf-8"))}
    por_ev = {}
    for c in ctrl:
        por_ev.setdefault(c["evidence_id"], []).append(c)
    troca_L, troca_M = {}, {}  # pergunta original -> (nova pergunta, pares)
    for e, cs in por_ev.items():
        q = cs[0]["pergunta_original"]
        qL, qM = q, q
        for c in cs:
            assert q.count(c["trecho_L"]) == 1
            qL = qL.replace(c["trecho_L"], c["trecho_Llinha"])
            qM = qM.replace(c["trecho_L"], dic[c["par_id"]]["trecho_M"])
        troca_L[q] = (qL, [c["par_id"] for c in cs])
        troca_M[q] = qM
    n_com = 0
    with open(saida, "w", encoding="utf-8") as f:
        for l in open(entrada, encoding="utf-8"):
            caso = json.loads(l)
            lo = caso["texto_O"].split("\n")
            lL, lM, pares = [], [], []
            for x in lo:
                q = x[3:] if x.startswith("Q: ") else None
                if q in troca_L:
                    lL.append("Q: " + troca_L[q][0]); lM.append("Q: " + troca_M[q]); pares += troca_L[q][1]
                else:
                    lL.append(x); lM.append(x)
            # verificações: mesmas linhas, só perguntas com L′ mudam, M restrito ⊆ pares de M
            assert len(lL) == len(lM) == len(lo)
            for a, b, c in zip(lo, lL, lM):
                if a != b or a != c:
                    assert a.startswith("Q: ") and a[3:] in troca_L
            assert set(pares) <= set(caso["pares_M"])
            caso["texto_Llinha"] = "\n".join(lL)
            caso["texto_M_restrito"] = "\n".join(lM)
            caso["pares_Llinha"] = pares
            caso["controle_Llinha"] = "v1"
            n_com += bool(pares)
            f.write(json.dumps(caso, ensure_ascii=False) + "\n")
    print(f"{n_com} casos com L′; MD5 {hashlib.md5(open(saida, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    if sys.argv[1] == "congelar":
        congelar()
    else:
        aplicar(sys.argv[2], sys.argv[3])
