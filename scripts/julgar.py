"""Juiz do acerto Top-5 (H-DDx, §4.3): cada diagnóstico previsto é comparado com a patologia correta.

Uso: python3 -I scripts/julgar.py <juiz_tag_ollama> <cache.jsonl> <corpus.jsonl> <respostas.jsonl> [mais respostas...] [--criterio]

- Prompt padrão (`hddx`): o do H-DDx, §4.3 (adotado pelos autores de trabalho anterior):
    "Is our predicted diagnosis correct (y/n)?\nPredicted diagnosis: [diagnosis], True diagnosis: [label] Answer [y/n]."
  Com `--criterio`: o prompt com critério explícito y / a / n de scripts/julgar_criterio.py (Emenda 10), aplicado às
  respostas; acerto estrito = só "y". O script julgar_criterio.py fica como está, para reproduzir o piloto.
- Julga cada par único (diagnóstico previsto, patologia correta) uma única vez e guarda em cache:
  o mesmo texto recebe sempre o mesmo veredito, em qualquer versão. O juiz não vê o texto do caso,
  então não tem como saber de qual versão veio a resposta.
- Temperatura 0, semente 0, num_ctx 2048 (o prompt tem ~40 tokens; sem isso o Ollama reserva contexto
  enorme e dois juízes em paralelo se expulsam da GPU a cada chamada).
- Parser v2 (2026-11-23; antes só em scripts/reparsear_juiz.py, que define a regra e é importado aqui):
  diagnóstico sem nenhuma letra → "n" sem consultar o juiz (motivo "dx_invalido"); vale só a resposta que COMEÇA
  por y / n (ou yes / no; com --criterio também "a"); qualquer outra → "n" (motivo "sem_veredito").
  Entradas antigas do cache (sem o campo "parser") são relidas com o v2 a partir do texto bruto guardado.
"""
import json, os, re, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reparsear_juiz import veredito_v2  # noqa: E402
from julgar_criterio import PROMPT as PROMPT_CRITERIO  # noqa: E402

PROMPT = ("Is our predicted diagnosis correct (y/n)?\n"
          "Predicted diagnosis: {dx}, True diagnosis: {label} Answer [y/n].")
INICIO_YAN = re.compile(r'^[\s"\'*`_\-–—:>\[\(]*(yes|no|y|a|n)\b', re.I)


def chamar(modelo, prompt, num_predict):
    body = {"model": modelo, "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": num_predict, "num_ctx": 2048},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["message"]["content"]


def veredito(dx, txt, criterio):
    """→ (veredito, motivo). Sem --criterio: exatamente o parser v2 de reparsear_juiz.py."""
    if not criterio:
        return veredito_v2(dx, txt)
    if not re.search(r"[A-Za-z]", dx or ""):
        return "n", "dx_invalido"
    m = INICIO_YAN.match(txt or "")
    return (m.group(1)[0].lower(), "inicio") if m else ("n", "sem_veredito")


def main():
    """Run this module's documented analysis using the provided experiment root."""
    args = [a for a in sys.argv[1:] if a != "--criterio"]
    criterio = "--criterio" in sys.argv
    juiz, cache_path, corpus = args[0], args[1], args[2]
    prompt_id = "criterio" if criterio else "hddx"
    modelo_prompt, num_predict = (PROMPT_CRITERIO, 64) if criterio else (PROMPT, 512)
    gold = {json.loads(l)["case_id"]: json.loads(l)["patologia"] for l in open(corpus, encoding="utf-8")}
    pares = set()
    for path in args[3:]:
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            for dx in (r["diagnosticos"] or [])[:5]:
                pares.add((dx.strip(), gold[r["case_id"]]))
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            c = json.loads(l)
            if c["juiz"] == juiz and c.get("prompt", "hddx") == prompt_id:
                cache[(c["dx"], c["label"])] = c
    novos = sorted(p for p in pares if p not in cache)
    print(f"juiz {juiz} [{prompt_id}] pares únicos: {len(pares)}; já julgados: {len(pares) - len(novos)}; "
          f"a julgar: {len(novos)}", flush=True)
    with open(cache_path, "a", encoding="utf-8") as f:
        for i, (dx, label) in enumerate(novos, 1):
            txt = "" if not re.search(r"[A-Za-z]", dx) else chamar(juiz, modelo_prompt.format(dx=dx, label=label), num_predict)
            v, mot = veredito(dx, txt, criterio)
            f.write(json.dumps({"juiz": juiz, "prompt": prompt_id, "parser": "v2", "dx": dx, "label": label,
                                "veredito": v, "motivo": mot, "texto": txt}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0:
                print(i, flush=True)


def ler_vereditos(cache_path, juiz, prompt_id="hddx"):
    """{(dx, label): veredito} com o parser v2 (relê entradas antigas a partir do texto bruto)."""
    out = {}
    for l in open(cache_path, encoding="utf-8"):
        c = json.loads(l)
        if c["juiz"] != juiz or c.get("prompt", "hddx") != prompt_id:
            continue
        out[(c["dx"], c["label"])] = c["veredito"] if c.get("parser") == "v2" else \
            veredito(c["dx"], c["texto"], prompt_id == "criterio")[0]
    return out


if __name__ == "__main__":
    main()
