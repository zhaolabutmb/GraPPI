#!/usr/bin/env python
"""Add ESM-2 residue features to existing base graph caches."""
import argparse
from pathlib import Path
import pickle
import sys

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from database_process.mp_pdb_process import save_pickle_exclusive, write_report
from utils.inference_utils import EsmEmbedder, apply_esm_features


def enrich_graph(sthg, embedder):
    graph = sthg.protein_graph
    sequences = {}
    for part in ('receptor', 'ligand'):
        features = graph[part].x
        if features.ndim != 2 or features.shape[1] != 25:
            raise ValueError(f'{part} must have 25-dimensional base features, got {tuple(features.shape)}.')
        sequences[part] = ''.join(
            sthg.AA_df.loc[sthg.AA_df['chain_type'] == part, 'res_letter'].tolist()
        )
        if len(sequences[part]) != features.shape[0]:
            raise ValueError(f'{part} sequence length does not match the graph nodes.')
    apply_esm_features(graph, sequences['receptor'], sequences['ligand'], embedder)
    return sthg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, help='Directory containing base graph pickles.')
    parser.add_argument('--output-dir', required=True, help='Separate directory for ESM graph pickles.')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--esm-dim', type=int, choices=(1280, 480), default=1280)
    parser.add_argument('--skip-existing', action='store_true',
                        help='Trust existing outputs; use only with the same inputs and settings.')
    args = parser.parse_args(argv)
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_dir.is_dir():
        parser.error(f'Input directory does not exist: {input_dir}')
    if input_dir == output_dir:
        parser.error('Input and output directories must be different.')
    files = sorted(input_dir.glob('*.pkl'))
    if not files:
        raise ValueError(f'No graph pickles found in {input_dir}.')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'CUDA was requested but is unavailable: {device}')
    output_dir.mkdir(parents=True, exist_ok=True)
    options = {'input_dir': str(input_dir), 'output_dir': str(output_dir),
               'device': str(device), 'esm_dim': args.esm_dim, 'skip_existing': args.skip_existing}
    pending = [path for path in files if not (output_dir / path.name).exists()]
    embedder = EsmEmbedder(args.esm_dim, device) if pending else None
    results = []
    for path in tqdm(files):
        target = output_dir / path.name
        if target.exists():
            if args.skip_existing:
                results.append({'name': path.stem, 'status': 'exists'})
            else:
                results.append({'name': path.stem, 'status': 'error',
                                'error': f'Output already exists: {target}'})
            continue
        try:
            with path.open('rb') as fh:
                sthg = pickle.load(fh)
            if embedder is None:
                raise RuntimeError('No ESM model was initialized for this graph.')
            enrich_graph(sthg, embedder)
            save_pickle_exclusive(sthg, target)
            results.append({'name': path.stem, 'status': 'success'})
        except Exception as exc:
            results.append({'name': path.stem, 'status': 'error',
                            'error': f'{type(exc).__name__}: {exc}'})
    summary = write_report(output_dir, 'esm', options, results)
    return 1 if summary.get('error', 0) else 0


if __name__ == '__main__':
    sys.exit(main())
