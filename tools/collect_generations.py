"""Combine new response files into the A/B groups used by the analysis pipeline."""
import argparse
import json
from pathlib import Path


def main():
    """Validate model names and unique experiment keys before writing any grouped files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('inputs', nargs='+', type=Path)
    args = parser.parse_args()
    groups = {'A': [], 'B': []}
    seen = set()
    allowed = {'Gemma-3-27B': 'A', 'Qwen3.6-27B': 'A', 'MedGemma-27B': 'B',
               'MediPhi': 'B', 'Phi-3.5-mini': 'B'}
    for path in args.inputs:
        if not path.is_file(): parser.error(f'Response file not found: {path}')
        try:
            for index, line in enumerate(path.read_text().splitlines(), 1):
                row = json.loads(line)
                key = (row['nome'], row['case_id'], row['versao'], row['rep'])
                if key[0] not in allowed: parser.error(f'Unknown model at {path}:{index}: {key[0]}')
                if key in seen: parser.error(f'Duplicate response key: {key}')
                seen.add(key);groups[allowed[key[0]]].append(row)
        except (ValueError, KeyError) as error: parser.error(f'Invalid response file {path}: {error}')
    if any((args.output / f'respostas_{group}.jsonl').exists() for group in groups):
        parser.error('Grouped response outputs already exist. Use a new output directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    for group, rows in groups.items():
        (args.output / f'respostas_{group}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    print(f'Grouped {len(seen)} unique responses in {args.output}')


if __name__ == '__main__': main()
