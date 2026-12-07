"""Rebuild corpus variants from external DDXPlus files and frozen dictionaries."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Validate source paths and rebuild into an output folder without altering inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary-dir', required=True, type=Path, help='External frozen dictionary folder')
    parser.add_argument('--ddxplus-dir', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/rebuilt_corpus')
    args = parser.parse_args()
    source = args.ddxplus_dir.resolve()
    if not args.dictionary_dir.is_dir(): parser.error('Frozen dictionary directory does not exist.')
    for name in ['test.csv', 'release_evidences.json', 'release_conditions.json']:
        if not (source / name).is_file(): parser.error(f'Required DDXPlus file missing: {source / name}')
    if args.output.exists(): parser.error('Output directory exists. Select a new directory to protect prior results.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='clinical-corpus-') as scratch:
        work = Path(scratch)
        shutil.copytree(args.dictionary_dir.resolve(), work / 'data/dicionario')
        (work / 'data/corpus').mkdir()
        def run(name, *arguments):
            subprocess.run([sys.executable, str(ROOT / 'scripts' / name), *map(str, arguments)], cwd=work, check=True)
        run('gerar_corpus.py', source / 'release_evidences.json', source / 'release_conditions.json', source / 'test.csv', 'v1')
        run('gerar_controle_Llinha.py', 'aplicar', 'data/corpus/corpus_v1.jsonl', 'data/corpus/corpus_v1_controle.jsonl')
        run('gerar_achados.py', 'aplicar', 'data/corpus/corpus_v1_controle.jsonl', 'data/corpus/corpus_v1_achados.jsonl')
        shutil.copytree(work / 'data/corpus', args.output)
    print(f'Rebuilt corpus: {args.output.resolve()}')


if __name__ == '__main__': main()
