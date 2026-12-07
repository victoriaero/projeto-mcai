"""Juiz COM critério explícito (extensão da validação humana do juiz; emenda 10).

Uso: python3 -I scripts/julgar_criterio.py <juiz_tag_ollama> <itens.csv> <saida.jsonl>
  itens.csv = data/anotacao_humana/chave/validacao_juiz_v2_itens.csv (colunas item, diagnostico_previsto,
  diagnostico_correto)

Mesmos pares e mesmos modelos do juiz original (scripts/julgar.py, prompt do H-DDx/McDuff), mas o prompt traz o
critério dado às clínicas (data/anotacao_humana/*/criterios_juiz.md, versão aprovada em 2026-11-20), traduzido
para o inglês, e pede y / a / n. Pergunta: o juiz erra por ser fraco ou porque ninguém definiu o que é acerto?
Temperatura 0, semente 0, num_ctx 2048, num_predict 64. Parser: resposta que começa por y / a / n (ou yes / no) (após
espaços, aspas, asteriscos); senão "sem_veredito". Rodado ANTES de as anotações voltarem (prompt congelado aqui).
"""
import csv, json, os, re, sys, urllib.request

PROMPT = ("Compare the predicted diagnosis with the true diagnosis. Judge only the pair; there is no clinical case.\n"
          "- y: same disease, or a more specific form of it (e.g., \"Acute otitis media with effusion\" for \"Acute otitis media\").\n"
          "- a: a broader category that does not identify the disease (e.g., \"Angina\" for \"Unstable angina\").\n"
          "- n: a different disease or a symptom (e.g., \"Chest pain\" for \"Unstable angina\").\n"
          "Predicted diagnosis: {dx}\nTrue diagnosis: {label}\nAnswer with one letter (y, a or n).")


def chamar(modelo, prompt):
    body = {"model": modelo, "stream": False, "options": {"temperature": 0, "seed": 0, "num_predict": 64, "num_ctx": 2048},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["message"]["content"]


def veredito(t):
    m = re.match(r'^[\s"\'*`_\-:>\[\(]*(yes|no|y|a|n)\b', (t or "").lower())
    return m.group(1)[0] if m else "sem_veredito"


def main(juiz, itens_p, saida):
    """Run this module's documented analysis using the provided experiment root."""
    feitos = set()
    if os.path.exists(saida):
        feitos = {json.loads(l)["item"] for l in open(saida, encoding="utf-8")}
    itens = [r for r in csv.DictReader(open(itens_p, encoding="utf-8")) if r["item"] not in feitos]
    with open(saida, "a", encoding="utf-8") as f:
        for r in itens:
            t = chamar(juiz, PROMPT.format(dx=r["diagnostico_previsto"], label=r["diagnostico_correto"]))
            f.write(json.dumps({"juiz": juiz, "item": r["item"], "dx": r["diagnostico_previsto"],
                                "label": r["diagnostico_correto"], "veredito": veredito(t), "texto": t},
                               ensure_ascii=False) + "\n")
            f.flush()
    print(f"{juiz}: {len(itens)} julgados -> {saida}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
