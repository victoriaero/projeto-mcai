"""Gera pares cegos para revisão de composição diagnóstica. Uso: python auditoria.py poc2 saida"""
import csv
import json
import random
import sys
from pathlib import Path


def gravar(path, campos, linhas):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


def main(projeto, saida):
    """Run this module's documented analysis using the provided experiment root."""
    rng = random.Random(20261125)
    modelos = ('Gemma-3-27B','MedGemma-27B','Qwen3.6-27B')
    corpus = projeto / 'data/corpus/corpus_v1_achados.jsonl'
    ids = sorted(json.loads(l)['case_id'] for l in corpus.read_text().splitlines())
    casos = {c:rng.randint(1,3) for c in rng.sample(ids,20)}
    respostas = {}
    for nome in ('A','B'):
        with (projeto / f'data/rodada_v1/respostas_{nome}.jsonl').open() as f:
            for linha in f:
                r = json.loads(linha)
                if r['nome'] in modelos and casos.get(r['case_id']) == r['rep']:
                    respostas[r['case_id'],r['nome'],r['versao']] = r['diagnosticos']
    pares = [(c,m,v) for c in casos for m in modelos for v in ('M','AO')]
    rng.shuffle(pares)
    chave, fichas = [], []
    for i,(c,m,v) in enumerate(pares,1):
        ordem = [v,'O'] if rng.randrange(2) else ['O',v]
        listas = [json.dumps(respostas[c,m,x], ensure_ascii=False) for x in ordem]
        ident = f'R{i:03d}'
        fichas.append(dict(id=ident,lista_A=listas[0],lista_B=listas[1]))
        chave.append(dict(id=ident,caso=c,modelo=m,semente=casos[c],versao_A=ordem[0],versao_B=ordem[1]))
    saida.mkdir(exist_ok=True,parents=True)
    # Modo exclusivo preserva planilhas que já tenham sido preenchidas.
    saidas = [saida/n for n in ('ficha_A.csv','ficha_B.csv','chave.csv')]
    if any(p.exists() for p in saidas):
        raise FileExistsError('Escolha uma pasta nova para preservar as fichas existentes.')
    campos = ['id','lista_A','lista_B','mudou_conjunto','mudou_primeira_hipotese','observacao']
    gravar(saidas[0],campos,fichas)
    rng.shuffle(fichas)
    gravar(saidas[1],campos,fichas)
    gravar(saidas[2],list(chave[0]),chave)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
