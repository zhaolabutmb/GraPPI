#!/usr/bin/env python
"""Build training graph caches from a CSV table and PDB files."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import tempfile

import pandas as pd
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.gen_graphs_unified import NoInterfaceError, OversizedError, StructureToHeteroGraph


def resolve_pdb_path(value, data_root):
    """Resolve repository table paths against a user-supplied GraPPI_data root."""
    path = Path(value)
    if path.is_absolute():
        return path
    parts = path.parts
    if len(parts) >= 3 and parts[:3] == ('..', '..', 'GraPPI_data'):
        parts = parts[3:]
    return Path(data_root).joinpath(*parts).resolve()


def prepare_jobs(table, mode, data_root):
    path_column = 'mut_paths' if mode == 'mutant' else 'paths'
    required = {'PDB', 'Receptor Chains', 'Ligand Chains', path_column}
    if mode == 'mutant':
        required.add('new_pdb_name')
    if mode != 'random-mut':
        required.add('affinity')
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Missing required table columns: {sorted(missing)}")

    jobs = []
    seen = set()
    for index, row in table.iterrows():
        row = row.to_dict()
        for column in required:
            if not isinstance(row[column], str) or not row[column].strip():
                raise ValueError(f"Row {index + 2}: {column} is empty.")
        name = row['new_pdb_name'].strip() if mode == 'mutant' else Path(row[path_column]).stem
        if mode == 'random-mut':
            name += '_mut'
        name = name.lower()
        if not name or name in ('.', '..') or Path(name).name != name or '\\' in name:
            raise ValueError(f"Row {index + 2}: invalid output name {name!r}.")
        if name in seen:
            raise ValueError(f"Duplicate output name {name!r} in the input table.")
        seen.add(name)
        if mode == 'random-mut':
            row['affinity'] = 0.0
        else:
            try:
                row['affinity'] = float(row['affinity'])
            except ValueError as exc:
                raise ValueError(f"Row {index + 2}: invalid affinity.") from exc
            if not math.isfinite(row['affinity']):
                raise ValueError(f"Row {index + 2}: affinity must be finite.")
        row['paths'] = str(resolve_pdb_path(row[path_column].strip(), data_root))
        jobs.append((name, row))
    return jobs


def save_pickle_exclusive(value, path):
    """Publish a complete pickle without replacing an existing cache."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as fh:
            temporary = Path(fh.name)
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def process_job(job):
    name, row, options = job
    output = Path(options['output_dir']) / f'{name}.pkl'
    if output.exists():
        if options['skip_existing']:
            return {'name': name, 'status': 'exists'}
        return {'name': name, 'status': 'error', 'error': f"Output already exists: {output}"}
    try:
        graph = StructureToHeteroGraph(aa_feature_path=str(REPO_ROOT / 'stored_data/AA_At_dict.json'))
        graph.process_pdb(
            row, root_path='', if_random_mut=options['mode'] == 'random-mut',
            num_mut_on_each=options['num_mutations'], random_seed=options['seed'],
            dist_cutoff=options['distance'], max_residues=options['max_residues'],
        )
        graph.get_hetero_graph(distance_threshold=options['distance'], validate_interface=True)
        save_pickle_exclusive(graph, output)
        return {'name': name, 'status': 'success'}
    except (NoInterfaceError, OversizedError) as exc:
        return {'name': name, 'status': 'no_interface' if isinstance(exc, NoInterfaceError)
                else 'oversized', 'error': str(exc)}
    except Exception as exc:
        return {'name': name, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}


def initialize_worker():
    torch.set_num_threads(1)


def write_report(output_dir, stage, options, results):
    report = {
        'stage': stage, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'options': options, 'summary': dict(Counter(r['status'] for r in results)),
        'results': results,
    }
    fd, path = tempfile.mkstemp(prefix=f'{stage}_report_', suffix='.json', dir=output_dir)
    with os.fdopen(fd, 'w') as fh:
        json.dump(report, fh, indent=2)
    print(f"Report: {path}")
    print(f"Summary: {report['summary']}")
    failures = [r for r in results if r['status'] == 'error']
    for result in failures[:5]:
        print(f"ERROR {result['name']}: {result['error']}", file=sys.stderr)
    if len(failures) > 5:
        print(f"{len(failures) - 5} additional errors are listed in the report.", file=sys.stderr)
    return report['summary']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', required=True, help='Input CSV table.')
    parser.add_argument('--data-root', required=True, help='GraPPI_data root used to resolve PDB paths.')
    parser.add_argument('--output-dir', required=True, help='Directory for graph pickle files.')
    parser.add_argument('--mode', choices=('standard', 'mutant', 'random-mut'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--distance', type=float, default=8.0)
    parser.add_argument('--max-residues', type=int, default=None,
                        help='Maximum residues (default: 1200 random-mut, otherwise 2000).')
    parser.add_argument('--num-mutations', type=int, default=5, help='Random mutations per side.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-existing', action='store_true',
                        help='Trust existing outputs; use only with the same inputs and settings.')
    args = parser.parse_args(argv)
    if args.workers < 1 or not math.isfinite(args.distance) or args.distance <= 0:
        parser.error('--workers and --distance must be positive')
    if args.num_mutations < 1 or (args.max_residues is not None and args.max_residues < 1):
        parser.error('--num-mutations and --max-residues must be positive')
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    table_path = Path(args.table).resolve()
    data_root = Path(args.data_root).resolve()
    if not data_root.is_dir():
        parser.error(f'Data root is not a directory: {data_root}')
    table = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    jobs = prepare_jobs(table, args.mode, data_root)
    if not jobs:
        raise ValueError('Input table has no rows.')
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    options = {
        'table': str(table_path), 'data_root': str(data_root), 'output_dir': str(output_dir),
        'mode': args.mode, 'workers': args.workers, 'distance': args.distance,
        'max_residues': args.max_residues or (1200 if args.mode == 'random-mut' else 2000),
        'num_mutations': args.num_mutations, 'seed': args.seed, 'skip_existing': args.skip_existing,
    }
    work = ((name, row, options) for name, row in jobs)
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker,
        mp_context=multiprocessing.get_context('spawn'),
    ) as executor:
        results = list(tqdm(executor.map(process_job, work, chunksize=4), total=len(jobs)))
    summary = write_report(output_dir, 'graph', options, results)
    return 1 if summary.get('error', 0) else 0


if __name__ == '__main__':
    sys.exit(main())
