"""Recompute analyses from external data in an isolated output workspace."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    'data/corpus/corpus_v1_achados.jsonl',
    'data/rodada_v1/respostas_A.jsonl', 'data/rodada_v1/respostas_B.jsonl',
    'data/rodada_v1/hdf1/mapeamento_olmo.jsonl',
    'data/raw/ddxplus/release_conditions.json',
    'data/raw/icd10cm/icd10cm-tabular-2026.xml',
    'data/interno/hddx/ddxplus_icd10cm.csv',
    'data/rodada_v1/hdf1/analise_parcial_olmo/resultados.json',
    'data/poc2/gravidade/cache_olmo.jsonl', 'data/poc2/gravidade/cache_mistral.jsonl',
    *[f'data/rodada_v1/juiz/cache_{name}.jsonl' for name in
      ['olmo_hddx', 'mistral_hddx', 'olmo_criterio', 'mistral_criterio']],
]


def run_script(workspace: Path, script: str, *arguments: str) -> None:
    """Run a stage with one BLAS thread, raising an error on failure."""
    print(f'Running {script}', flush=True)
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', PYTHONHASHSEED='0', MPLBACKEND='Agg')
    subprocess.run([sys.executable, str(workspace / script), *map(str, arguments)],
                   cwd=workspace, env=environment, check=True)


def main() -> None:
    """Validate external inputs and run copied code without changing the source data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='External experiment root containing data/corpus and data/rodada_v1')
    parser.add_argument('--ddxplus-dir', type=Path, required=True,
                        help='External DDXPlus directory containing test.csv')
    parser.add_argument('--nyu-table', type=Path, required=True,
                        help='External 2017_icd10_hesr.csv for severity sensitivity')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reproduction')
    args = parser.parse_args()
    source = args.data_root.resolve()
    missing = [str(source / name) for name in INPUTS if not (source / name).is_file()]
    for path in [args.ddxplus_dir / 'test.csv', args.nyu_table]:
        if not path.is_file(): missing.append(str(path))
    if missing: parser.error('Missing external inputs:\n' + '\n'.join(missing))
    workspace = args.output.resolve()
    if workspace.exists(): parser.error('Output already exists; select a new directory.')
    try:
        workspace.mkdir(parents=True)
        for name in ['scripts', 'analysis', 'paper', 'config']:
            shutil.copytree(ROOT / name, workspace / name,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for relative in INPUTS:
            target = workspace / relative;target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source / relative)
        (workspace / 'data/raw/ddxplus/test.csv').symlink_to((args.ddxplus_dir / 'test.csv').resolve())
        shutil.copy2(args.nyu_table, workspace / 'analysis/gravidade/2017_icd10_hesr.csv')
        base = 'data/rodada_v1'
        facets = [f'{name}={base}/juiz/cache_{name}.jsonl:{tag}:{criterion}'
                  for name, tag, criterion in [
                      ('olmo_hddx', 'olmo-3.1:32b-instruct', 'hddx'),
                      ('mistral_hddx', 'mistral-small:22b', 'hddx'),
                      ('olmo_criterio', 'olmo-3.1:32b-instruct', 'criterio'),
                      ('mistral_criterio', 'mistral-small:22b', 'criterio')]]
        run_script(workspace, 'scripts/analisar_rodada_v1.py',
                   'data/corpus/corpus_v1_achados.jsonl', base + '/analise', '--resp',
                   base + '/respostas_A.jsonl', base + '/respostas_B.jsonl', '--faceta', *facets)
        for script in ['transitions.py', 'perfis/analisar.py', 'perfis/top5_f1_controle.py',
                       'validade/camadas.py', 'validade/ranking.py', 'robustez/robustez.py',
                       'robustez/composicao.py', 'gravidade/analisar.py', 'gravidade/auditar_ic.py',
                       'gravidade/aprofundamento/analisar.py', 'juiz_casos_graves/examinar.py',
                       'figuras_artigo/gerar.py']:
            arguments = [str(workspace)]
            if script.startswith('robustez/'): arguments.append(str(workspace / 'analysis/robustez'))
            run_script(workspace, 'analysis/' + script, *arguments)
        run_script(workspace, 'paper/gerar_figuras_resultados.py', str(workspace), str(workspace / 'analysis'))
        print(f'Results and figures: {workspace}')
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Reproduction failed: {error}\n')


if __name__ == '__main__': main()
