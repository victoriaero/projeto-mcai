"""Regenerate correctness and list transitions used to interpret the mean contrasts."""
import csv
import json
from pathlib import Path
import sys


def main():
    """Pair answers by patient and seed, preserving invalid-list error handling."""
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root / 'scripts'))
    from analisar_rodada_v1 import acertos, norm
    from julgar import ler_vereditos
    gold = {r['case_id']: r['patologia'] for r in map(json.loads, (root / 'data/corpus/corpus_v1_achados.jsonl').read_text().splitlines())}
    responses = {}
    models = []
    for name in ['A', 'B']:
        for row in map(json.loads, (root / f'data/rodada_v1/respostas_{name}.jsonl').read_text().splitlines()):
            if row['nome'] not in models: models.append(row['nome'])
            responses[row['nome'], row['case_id'], row['versao'], row['rep']] = row['diagnosticos']
    models = json.loads((root / 'data/rodada_v1/analise/resultados.json').read_text())['modelos']
    judgments = ler_vereditos(root / 'data/rodada_v1/juiz/cache_olmo_hddx.jsonl', 'olmo-3.1:32b-instruct')
    accuracy, missing = acertos(responses, gold, judgments)
    if missing: raise ValueError(f'Missing {missing} diagnosis/reference verdicts')
    rows = []
    for model in models:
        for base, variant in [('O', 'M'), ('O', 'AO'), ('AO', 'AM'), ('Llinha', 'Mr')]:
            row = dict(modelo=model, base=base, versao=variant,
                       acerto_00=0, acerto_01=0, acerto_10=0, acerto_11=0,
                       pares_com_duas_listas=0, sem_lista_em_algum_lado=0,
                       lista_mudou=0, lista_mudou_acerto_igual=0)
            for key, left in responses.items():
                if key[0] != model or key[2] != base: continue
                other = (model, key[1], variant, key[3])
                if other not in responses: continue
                right = responses[other]
                a, b = accuracy[key], accuracy[other]
                row[f'acerto_{a}{b}'] += 1
                if left is None or right is None:
                    row['sem_lista_em_algum_lado'] += 1
                    continue
                row['pares_com_duas_listas'] += 1
                changed = [norm(x) for x in left[:5]] != [norm(x) for x in right[:5]]
                row['lista_mudou'] += changed
                row['lista_mudou_acerto_igual'] += changed and a == b
            rows.append(row)
    with (root / 'analysis/transicoes.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


if __name__ == '__main__': main()
