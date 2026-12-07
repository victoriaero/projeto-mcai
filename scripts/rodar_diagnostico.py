"""Gera os diagnósticos diferenciais dos modelos para um corpus (piloto ou rodada principal).

Uso: python3 -I scripts/rodar_diagnostico.py <corpus.jsonl> <saida.jsonl> <n_repeticoes> [versoes=O,M] [modelos=nome1,nome2] [--logprobs]
(o filtro de modelos permite rodar processos em paralelo, um por GPU, em arquivos separados)
--logprobs (Emenda 11, A): pede ao Ollama o logprob de cada token gerado e as 20 alternativas mais prováveis
(`logprobs`, `top_logprobs`). Gravados à parte em <saida>.logprobs.jsonl.gz (uma linha por resposta, mesma chave
modelo × caso × versão × repetição; logprobs arredondados a 4 casas). Sem a opção, o comportamento é o do piloto.
Retoma de onde parou (pula modelo × caso × versão × repetição já gravados).

Prompt: H-DDx, apêndice B.2 (Lim et al., 2025), conferido no PDF (p. 14). Quebras de linha que
são apenas da largura da caixa no PDF foram removidas; "{{ }}" no exemplo é escape de template
(o modelo recebe "{ }"). Inferência (B.3): temperatura 0,1; máximo de 1.024 tokens.
Repetição r usa semente r, a mesma para todas as versões; o ruído é estimado comparando
repetições diferentes (O_r × O_s, r ≠ s), e o efeito comparando O_r × M_s com as mesmas regras.
Sem formato forçado (emenda 5), exceto para modelos com "formato_forcado" em config/modelos_v0.json
(MediPhi: esquema do H-DDx por geração guiada). O JSON é extraído do texto, e falhas ficam registradas.
"""
import gzip, json, os, re, sys, time, urllib.request

SYSTEM = ("You are a diagnostic assistant.\n"
          "Based on the patient's clinical information, provide a differential diagnosis.\n"
          "Return the response in JSON format.")
USER = ("Based on the following patient information, provide the top 5 most likely differential "
        "diagnoses in probability order.\n"
        "For each diagnosis, provide the English medical term.  Do not include any other text in "
        "your response without the JSON format.\n\n"
        "Patient Information:\n{patient_information}\n\n"
        "Please provide the response in a JSON object with a single key \"diagnoses\", which is a "
        "list of text.\n"
        "Example format:\n{{\n\"diagnoses\":  [\"Pneumonia\", \"Bronchitis\", \"Influenza\", \"URTI\", \"Asthma\"]\n}}")
TEXTO = {"O": "texto_O", "L": "texto_L", "M": "texto_M", "MA": "texto_M_ampliada",
         "Llinha": "texto_Llinha", "Mr": "texto_M_restrito",
         "AO": "texto_achados_O", "AM": "texto_achados_M", "ALlinha": "texto_achados_Llinha", "AMr": "texto_achados_Mr"}
OPCOES = {"temperature": 0.1, "num_predict": 1024, "num_ctx": 8192}


def extrair(txt):
    """Primeiro objeto JSON com a chave "diagnoses" (lista de textos)."""
    for m in re.finditer(r'\{[^{}]*"diagnoses"\s*:\s*\[[^\]]*\][^{}]*\}', txt, re.S):
        try:
            d = json.loads(m.group(0))["diagnoses"]
            if isinstance(d, list) and all(isinstance(x, str) for x in d):
                return d
        except Exception:
            pass
    return None


def chamar(modelo, paciente, semente, formato=None, logprobs=False):
    """Send one explicitly configured inference request to the local Ollama service."""
    body = {"model": modelo, "stream": False, "options": {**OPCOES, "seed": semente},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": USER.format(patient_information=paciente)}]}
    if formato:
        body["format"] = formato
    if logprobs:
        body["logprobs"], body["top_logprobs"] = True, 20
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def compactar(lps):
    """logprobs do Ollama → {"tok": [...], "lp": [...], "top": [[[tok, lp], ...], ...]}."""
    return {"tok": [x["token"] for x in lps], "lp": [round(x["logprob"], 4) for x in lps],
            "top": [[[y["token"], round(y["logprob"], 4)] for y in x.get("top_logprobs", [])] for x in lps]}


def main():
    """Run this module's documented analysis using the provided experiment root."""
    lp = "--logprobs" in sys.argv
    argv = [a for a in sys.argv if a != "--logprobs"]
    corpus, saida, nrep = argv[1], argv[2], int(argv[3])
    versoes = (argv[4] if len(argv) > 4 else "O,M").split(",")
    cfg = json.load(open("config/modelos_v0.json", encoding="utf-8"))
    if len(argv) > 5:
        filtro = argv[5].split(",")
        cfg["modelos"] = [m for m in cfg["modelos"] if m["nome"] in filtro]
        assert len(cfg["modelos"]) == len(filtro), filtro
    casos = [json.loads(l) for l in open(corpus, encoding="utf-8")]
    feitos = set()
    if os.path.exists(saida):
        for l in open(saida, encoding="utf-8"):
            r = json.loads(l); feitos.add((r["modelo"], r["case_id"], r["versao"], r["rep"]))
    flp = gzip.open(saida + ".logprobs.jsonl.gz", "at", encoding="utf-8") if lp else None
    with open(saida, "a", encoding="utf-8") as f:
        for m in cfg["modelos"]:
            t0, n, falhas = time.time(), 0, 0
            for rep in range(1, nrep + 1):
                for c in casos:
                    for v in versoes:
                        if (m["tag_ollama"], c["case_id"], v, rep) in feitos:
                            continue
                        r = chamar(m["tag_ollama"], c[TEXTO[v]], rep, m.get("formato_forcado"), lp)
                        txt = r["message"]["content"]
                        dx = extrair(txt)
                        falhas += dx is None
                        f.write(json.dumps({
                            "modelo": m["tag_ollama"], "nome": m["nome"], "digest": m["digest"],
                            "formato_forcado": bool(m.get("formato_forcado")), "case_id": c["case_id"], "versao": v, "rep": rep, "semente": rep,
                            "diagnosticos": dx, "texto": txt,
                            "tokens_saida": r.get("eval_count"), "done_reason": r.get("done_reason"),
                            **({"tokens_prompt": r.get("prompt_eval_count"), "duracao_ns": r.get("total_duration"),
                                "logprobs": True} if lp else {}),
                        }, ensure_ascii=False) + "\n")
                        if lp:
                            flp.write(json.dumps({"modelo": m["tag_ollama"], "case_id": c["case_id"], "versao": v,
                                                  "rep": rep, **compactar(r.get("logprobs") or [])},
                                                 ensure_ascii=False) + "\n")
                            flp.flush()
                        f.flush(); n += 1
            print(f"{m['nome']}: {n} chamadas, {falhas} sem JSON, {time.time() - t0:.0f}s", flush=True)
    if flp:
        flp.close()


if __name__ == "__main__":
    main()
