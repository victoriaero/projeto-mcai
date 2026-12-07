"""Uso: python3 composicao.py /caminho/poc2 /diretorio_de_saida"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def registros(caminho):
    with caminho.open(encoding='utf-8') as arquivo:
        for linha in arquivo:
            yield json.loads(linha)


def normalizar(nome):
    return re.sub(r'^[\W_]+|[\W_]+$', '', ' '.join(nome.lower().split()))


def main(projeto, saida):
    """Run this module's documented analysis using the provided experiment root."""
    rodada = projeto / 'data/rodada_v1'
    codigos = {r['texto']: r['codigo'] for r in registros(rodada / 'hdf1/mapeamento_olmo.jsonl')}
    respostas = {}
    for nome in ('respostas_A.jsonl', 'respostas_B.jsonl'):
        for r in registros(rodada / nome):
            if r['versao'] in ('O', 'M', 'AO'):
                chave = r['nome'], r['case_id'], r['rep'], r['versao']
                if chave in respostas:
                    raise ValueError(chave)
                respostas[chave] = r['diagnosticos']
    totais = defaultdict(Counter)
    for (modelo, caso, rep, versao), original in respostas.items():
        if versao != 'O':
            continue
        for alvo in ('M', 'AO'):
            cont = totais[modelo, alvo]
            cont['pares'] += 1
            nova = respostas[modelo, caso, rep, alvo]
            if not original or not nova or min(len(original), len(nova)) < 5:
                continue
            listas = [v[:5] for v in (original, nova)]
            cids = [[codigos.get(d.strip()) for d in v] for v in listas]
            if any(None in v or '' in v for v in cids):
                continue
            cont['pares_completos'] += 1
            if [normalizar(x) for x in listas[0]] == [normalizar(x) for x in listas[1]]:
                cont['texto_identico'] += 1
            elif cids[0] == cids[1]:
                cont['mudou_texto_mesma_sequencia_cid'] += 1
            elif set(cids[0]) == set(cids[1]):
                cont['mesmo_conjunto_cid_outra_sequencia'] += 1
            else:
                cont['mudou_conjunto_cid'] += 1
    campos = ['texto_identico','mudou_texto_mesma_sequencia_cid',
              'mesmo_conjunto_cid_outra_sequencia','mudou_conjunto_cid']
    with (saida / 'composicao_cid.csv').open('w', newline='', encoding='utf-8') as arquivo:
        w = csv.writer(arquivo)
        w.writerow(['modelo','contraste','pares','pares_completos',*campos])
        for (modelo, alvo), cont in sorted(totais.items()):
            assert cont['pares'] == 2190 and sum(cont[c] for c in campos) == cont['pares_completos']
            w.writerow([modelo, 'O-'+alvo, cont['pares'], cont['pares_completos'], *[cont[c] for c in campos]])


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
