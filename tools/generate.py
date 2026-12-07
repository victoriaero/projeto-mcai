"""Generate a small or full diagnostic experiment using explicitly configured Ollama tags."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def main():
    """Select cases, validate local model availability and call the original generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', required=True, type=Path, help='External corpus JSONL produced by preprocessing')
    parser.add_argument('--model', required=True, help='Name in config/modelos_v0.json, e.g. Gemma-3-27B')
    parser.add_argument('--tag', required=True, help='Locally installed Ollama tag; no weights are downloaded automatically')
    parser.add_argument('--cases', type=int, default=2, help='First N frozen cases; 730 selects the full corpus')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.cases <= 730 or args.repetitions < 1: parser.error('cases must be 1..730 and repetitions must be positive')
    if args.output.exists(): parser.error('Output exists. Use a new path to avoid mixing experiments.')
    cfg = json.loads((ROOT / 'config/modelos_v0.json').read_text())
    chosen = [m for m in cfg['modelos'] if m['nome'] == args.model]
    if not chosen: parser.error(f'Unknown model: {args.model}')
    try:
        tags = json.load(urllib.request.urlopen('http://localhost:11434/api/tags', timeout=10))['models']
        actual = next((m for m in tags if m['name'] == args.tag), None)
        if actual is None: parser.error(f'Ollama tag not installed: {args.tag}')
    except OSError as error: parser.error(f'Ollama is not reachable at localhost:11434: {error}')
    chosen[0]['tag_ollama'] = args.tag
    chosen[0]['digest'] = actual['digest']
    if not args.corpus.is_file(): parser.error(f'Corpus not found: {args.corpus}')
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(line) for line in args.corpus.open()][:args.cases]
    with tempfile.TemporaryDirectory(prefix='clinical-generation-') as directory:
        work = Path(directory);(work / 'config').mkdir()
        (work / 'config/modelos_v0.json').write_text(json.dumps({**cfg, 'modelos': chosen}))
        for subset, versions in [(cases, 'O,M,AO,AM'), ([c for c in cases if c.get('pares_Llinha')], 'Mr,Llinha,AMr,ALlinha')]:
            if not subset: continue
            entry = work / 'input.jsonl'
            entry.write_text(''.join(json.dumps(c) + '\n' for c in subset))
            subprocess.run([sys.executable, str(ROOT / 'scripts/rodar_diagnostico.py'), str(entry), str(args.output), str(args.repetitions), versions, args.model], cwd=work, check=True)
    args.output.with_suffix('.metadata.json').write_text(json.dumps({'model': chosen[0], 'cases': args.cases, 'repetitions': args.repetitions, 'note': 'New run; not a replacement for frozen publication responses.'}, indent=2))


if __name__ == '__main__': main()
