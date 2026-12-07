"""Contrastes exploratórios da rodada v1. Uso: python robustez.py /caminho/poc2 pasta_saida"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def linhas(path):
    with path.open(encoding="utf-8") as entrada:
        for linha in entrada:
            yield json.loads(linha)


def salvar(path, linhas_saida):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_saida[0]))
        w.writeheader()
        w.writerows(linhas_saida)


def intervalos(medidas, patologias):
    # Cada linha é um paciente. Mesmos pesos para todos os estimadores.
    """Bootstrap patients within pathology and calculate marginal and simultaneous intervals."""
    nomes = list(medidas)
    matriz = np.column_stack([medidas[k] for k in nomes])
    mascara = np.isfinite(matriz).astype(float)
    valores = np.nan_to_num(matriz)
    centro = valores.sum(axis=0) / mascara.sum(axis=0)
    rng = np.random.default_rng(20261125)
    grupos = [np.flatnonzero(patologias == p) for p in np.unique(patologias)]
    simulacoes = []
    for _ in range(100):
        pesos = np.zeros((100, len(patologias)))
        for grupo in grupos:
            n = len(grupo)
            pesos[:, grupo] = rng.multinomial(n, np.full(n, 1 / n), size=100)
        simulacoes.append((pesos @ valores) / (pesos @ mascara))
    boot = np.vstack(simulacoes)
    desvio = boot.std(axis=0, ddof=1)
    ativos = desvio > 1e-12
    maximo = np.max(np.abs((boot[:, ativos]-centro[ativos]) / desvio[ativos]), axis=1)
    fator = np.quantile(maximo, 0.95)
    limites = np.quantile(boot, [0.025, 0.975], axis=0)
    resultado = []
    for j, (modelo, medida) in enumerate(nomes):
        resultado.append(dict(modelo=modelo, medida=medida, casos=int(mascara[:,j].sum()),
                              estimativa_pp=100*centro[j], ic95_inf=100*limites[0,j],
                              ic95_sup=100*limites[1,j], simult95_inf=100*(centro[j]-fator*desvio[j]),
                              simult95_sup=100*(centro[j]+fator*desvio[j])))
    return resultado


def main(projeto, saida):
    """Run this module's documented analysis using the provided experiment root."""
    sys.path.insert(0, str(projeto / "scripts"))
    from analisar_rodada_v1 import norm, acertos
    from julgar import ler_vereditos

    rodada = projeto / "data/rodada_v1"
    corpus = list(linhas(projeto / "data/corpus/corpus_v1_achados.jsonl"))
    ids = [r["case_id"] for r in corpus]
    gold = {r["case_id"]: r["patologia"] for r in corpus}
    patologias = np.array([gold[c] for c in ids])
    respostas = {}
    for f in ("respostas_A.jsonl","respostas_B.jsonl"):
        for r in linhas(rodada / f):
            k = r["nome"], r["case_id"], r["versao"], r["rep"]
            if k in respostas:
                raise ValueError(f"Chave duplicada: {k}")
            respostas[k] = r["diagnosticos"]
    referencia = json.loads((rodada / "analise/resultados.json").read_text())
    modelos = referencia["modelos"]
    esperado = {(m,r["case_id"],v,s) for m in modelos for r in corpus
                for v in (["O","M","AO","AM"] + (["Mr","Llinha","AMr","ALlinha"] if r["pares_Llinha"] else []))
                for s in (1,2,3)}
    assert respostas.keys() == esperado and len(esperado) == 72300
    vereditos = {}
    for juiz, tag in (("olmo", "olmo-3.1:32b-instruct"), ("mistral","mistral-small:22b")):
        for prompt in ("hddx","criterio"):
            f = juiz+"_"+prompt
            v = ler_vereditos(rodada / f"juiz/cache_{f}.jsonl", tag, prompt)
            vereditos[f], faltam = acertos(respostas,gold,v)
            assert faltam == 0
    cid = {r["texto"]:r["codigo"] for r in linhas(rodada / "hdf1/mapeamento_olmo.jsonl")}
    medidas, formatos, auditoria, audit_cid = {}, {}, [], []
    for m in modelos:
        def chaves(c, v):
            return [(m,c,v,i) for i in (1,2,3)]
        medias = {}
        for f, acerto in vereditos.items():
            a = {v: np.array([np.mean([acerto[k] for k in chaves(c,v)]) for c in ids])
                 for v in ("O","M","AO","AM")}
            for v in a:
                assert np.isclose(a[v].mean(), referencia["facetas"][f]["acerto"][m][v])
            medias[f] = a
            formatos[m,f] = a["AO"] - a["O"]
            medidas[m,"formato_"+f] = formatos[m,f]
        a = medias["olmo_hddx"]
        medidas[m,"interacao_formato_registro"] = (a["AM"]-a["AO"]) - (a["M"]-a["O"])
        medidas[m,"mudanca_juiz_no_efeito_formato"] = formatos[m,"mistral_hddx"] - formatos[m,"olmo_hddx"]
        for juiz in ("olmo","mistral"):
            medidas[m,"mudanca_criterio_no_efeito_formato_"+juiz] = formatos[m,juiz+"_criterio"] - formatos[m,juiz+"_hddx"]
        if m in ("Qwen3.6-27B","MedGemma-27B"):
            for v in ("O","AO"):
                formatos[m,v] = a[v]

        controle = []
        diferenca_cid = {nivel: [] for nivel in ("exato","categoria")}
        completos = 0
        soma_cid_categoria = 0
        falhas = defaultdict(int)
        efeito_validos = []
        for c in ids:
            leigo, mudancas = [], defaultdict(list)
            ganhos_validos = []
            for rep in (1,2,3):
                def lista(v):
                    d = respostas.get((m,c,v,rep))
                    return [x.strip() for x in d[:5]] if d else None
                base, med, ach = (lista(v) for v in ("O","M","AO"))
                for v, lst in (("O",base),("AO",ach)):
                    falhas[v] += lst is None
                if base is not None and ach is not None:
                    ac = vereditos["olmo_hddx"]
                    ganhos_validos.append(ac[m,c,"AO",rep]-ac[m,c,"O",rep])
                mr, ll = lista("Mr"), lista("Llinha")
                if all((base,mr,ll)):
                    o,t,l = [[norm(d) for d in v] for v in (base,mr,ll)]
                    leigo.append(int(o!=t)-int(o!=l))
                if any(not v or len(v)!=5 for v in (base,med,ach)):
                    continue
                trios = [[cid.get(d) for d in v] for v in (base,med,ach)]
                if not all(all(v) for v in trios):
                    continue
                completos += 1
                for nivel in diferenca_cid:
                    o,t,l = [{x if nivel=="exato" else x[:3] for x in v} for v in trios]
                    diferenca = int(o != l) - int(o != t)
                    mudancas[nivel].append(diferenca)
                    if nivel == "categoria":
                        soma_cid_categoria += diferenca
            controle.append(np.mean(leigo) if leigo else np.nan)
            efeito_validos.append(np.mean(ganhos_validos) if ganhos_validos else np.nan)
            for nivel in diferenca_cid:
                xs = mudancas[nivel]
                diferenca_cid[nivel].append(np.mean(xs) if xs else np.nan)
        medidas[m,"troca_textual_medica_menos_parafrase_leiga"] = controle
        for nivel,x in diferenca_cid.items():
            medidas[m,"mudanca_conjunto_formato_menos_registro_"+nivel] = x
        total = 3 * len(ids)
        sem_mapa = total - completos
        audit_cid.append(dict(modelo=m, trios_completos=completos, total_trios=total,
                              casos_com_trio=sum(np.isfinite(diferenca_cid["exato"])),
                              delta_categoria_trios_pp=100*soma_cid_categoria/completos,
                              limite_categoria_inf_pp=100*(soma_cid_categoria-sem_mapa)/total,
                              limite_categoria_sup_pp=100*(soma_cid_categoria+sem_mapa)/total))
        # A pontuação do protocolo vale zero quando falha o JSON. Se o acerto
        # latente dessas respostas fosse desconhecido, cada um poderia valer 0 ou 1.
        efeito = formatos[m,"olmo_hddx"].mean()
        auditoria.append(dict(modelo=m, total_por_braco=3*len(ids),invalidas_O=falhas["O"],invalidas_AO=falhas["AO"],
                              delta_protocolo_pp=100*efeito,limite_inferior_pp=100*(efeito-falhas["O"]/(3*len(ids))),
                              limite_superior_pp=100*(efeito+falhas["AO"]/(3*len(ids))),
                              casos_com_par_valido=sum(np.isfinite(efeito_validos)),delta_pares_validos_pp=100*np.nanmean(efeito_validos)))
    par = "MedGemma menos Qwen"
    for v in ("O","AO"):
        medidas[par,"vantagem_"+v] = formatos["MedGemma-27B",v]-formatos["Qwen3.6-27B",v]
    medidas[par,"mudanca_da_vantagem"] = medidas[par,"vantagem_AO"]-medidas[par,"vantagem_O"]
    saida.mkdir(parents=True,exist_ok=True)
    salvar(saida / "contrastes.csv",intervalos(medidas,patologias))
    salvar(saida / "sensibilidade_json.csv",auditoria)
    salvar(saida / "cobertura_cid.csv",audit_cid)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
