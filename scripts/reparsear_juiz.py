"""Parser v2 dos vereditos do juiz (corrige o problema conhecido de scripts/julgar.py; ver data/README.md).

Uso: python3 -I scripts/reparsear_juiz.py <juiz_v1.jsonl> <saida_v2.jsonl>

Não chama o juiz de novo: relê o texto bruto já guardado em cache e grava um arquivo novo (o v1 fica intacto).
Regras (v2):
  1. diagnóstico previsto sem nenhuma letra ("", ",", ". .", ": [1,0.95],") → veredito "n", motivo
     "dx_invalido" (não é um diagnóstico; o juiz nem deveria ser consultado);
  2. resposta que COMEÇA por y / n / yes / no (ignorando espaços, aspas, asteriscos e pontuação inicial) → esse
     veredito, motivo "inicio";
  3. qualquer outra resposta (recusa, pedido de esclarecimento, explicação sem veredito no início) → veredito
     "n", motivo "sem_veredito" (conservador: só conta acerto o "sim" explícito), e marcada para conferência.
v1 extraía a PRIMEIRA ocorrência de y/n/yes/no em qualquer ponto do texto, então recusas como
'I can't answer "yes" or "no"…' viravam "y". Campos novos: veredito (v2), veredito_v1, motivo.
"""
import json, re, sys

INICIO = re.compile(r'^[\s"\'*`_\-–—:>\[\(]*(yes|no|y|n)\b', re.I)


def veredito_v2(dx, texto):
    if not re.search(r"[A-Za-z]", dx or ""):
        return "n", "dx_invalido"
    m = INICIO.match(texto or "")
    if m:
        return m.group(1)[0].lower(), "inicio"
    return "n", "sem_veredito"


def main(ent, sai):
    """Run this module's documented analysis using the provided experiment root."""
    n, mud, mot = 0, 0, {}
    with open(sai, "w", encoding="utf-8") as f:
        for l in open(ent, encoding="utf-8"):
            d = json.loads(l)
            v, m = veredito_v2(d["dx"], d["texto"])
            d = {**d, "veredito_v1": d["veredito"], "veredito": v, "motivo": m}
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1; mud += d["veredito_v1"] != v; mot[m] = mot.get(m, 0) + 1
            if d["veredito_v1"] != v:
                print(f"  {d['veredito_v1']}→{v} [{m}] {d['dx'][:50]!r} | {d['label']} | {d['texto'][:80]!r}")
    print(f"{ent}: {n} pares; vereditos alterados {mud}; motivos {mot}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
