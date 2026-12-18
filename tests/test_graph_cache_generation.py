import json
import pickle
from pathlib import Path

import pandas as pd
import pytest
import torch

from database_process import add_esm_to_graphs
from database_process.add_esm_to_graphs import enrich_graph
from database_process.mp_pdb_process import main, prepare_jobs, resolve_pdb_path


def _write_pdb(path, mutant=False):
    lines = []
    atom = 1
    for chain, y in (('A', 0.0), ('B', 3.0)):
        for number, residue in enumerate(('ALA', 'CYS', 'SER'), 1):
            if mutant and chain == 'A' and number == 2:
                residue = 'TYR'
            x = number * 3.0 + (0.5 if mutant and number == 2 else 0)
            lines.append(
                f"ATOM  {atom:5d}  CA  {residue:3s} {chain}{number:4d}    "
                f"{x:8.3f}{y:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}           C\n"
            )
            atom += 1
        lines.append('TER\n')
    path.write_text(''.join(lines) + 'END\n')


def _load(path):
    with path.open('rb') as fh:
        return pickle.load(fh)


def test_cpu_modes_use_foldx_coordinates_and_preserve_random_mutations(tmp_path):
    root = tmp_path / 'data'
    (root / 'PDB').mkdir(parents=True)
    _write_pdb(root / 'PDB' / 'wt.pdb')
    _write_pdb(root / 'PDB' / 'mut.pdb', mutant=True)
    row = {'PDB': 'WT', 'Receptor Chains': 'A', 'Ligand Chains': 'B',
           'paths': '../../GraPPI_data/PDB/wt.pdb', 'mut_paths': 'PDB/mut.pdb',
           'new_pdb_name': 'wt_1', 'Mutations': 'A_C2Y', 'affinity': '4.5'}
    table = tmp_path / 'table.csv'
    pd.DataFrame([row]).to_csv(table, index=False)
    paths = {}
    for mode in ('standard', 'mutant', 'random-mut'):
        output = tmp_path / mode
        args = ['--table', str(table), '--data-root', str(root), '--output-dir', str(output),
                '--mode', mode, '--workers', '2', '--num-mutations', '1']
        assert main(args) == 0
        paths[mode] = output
    wt = _load(paths['standard'] / 'wt.pkl')
    mutant = _load(paths['mutant'] / 'wt_1.pkl')
    random_mut = _load(paths['random-mut'] / 'wt_mut.pkl')
    assert wt.AA_df.loc[1, 'res_letter'] == 'C'
    assert mutant.AA_df.loc[1, 'res_letter'] == 'Y'
    assert mutant.AA_df.loc[1, 'atom_coords'] != wt.AA_df.loc[1, 'atom_coords']
    assert mutant.protein_graph.y.item() == pytest.approx(4.5)
    assert len(random_mut.mut_info.split(',')) == 2
    assert random_mut.protein_graph.y.item() == 0.0
    assert (wt.AA_df['res_letter'] != random_mut.AA_df['res_letter']).sum() == 2
    args = ['--table', str(table), '--data-root', str(root),
            '--output-dir', str(paths['standard']), '--mode', 'standard', '--workers', '1']
    assert main(args) == 1
    assert main(args + ['--skip-existing']) == 0
    reports = [json.loads(p.read_text()) for p in paths['standard'].glob('graph_report_*.json')]
    assert any(r['summary'].get('error') == 1 for r in reports)


def test_input_validation_and_portable_paths(tmp_path):
    assert resolve_pdb_path('../../GraPPI_data/PDB/a.pdb', tmp_path) == tmp_path / 'PDB/a.pdb'
    assert resolve_pdb_path('PDB/a.pdb', tmp_path) == tmp_path / 'PDB/a.pdb'
    row = {'PDB': 'a', 'Receptor Chains': 'A', 'Ligand Chains': 'B',
           'paths': 'PDB/a.pdb', 'affinity': '1'}
    with pytest.raises(ValueError, match='Duplicate output name'):
        prepare_jobs(pd.DataFrame([row, row]), 'standard', tmp_path)
    with pytest.raises(ValueError, match='mut_paths'):
        prepare_jobs(pd.DataFrame([row]), 'mutant', tmp_path)


def test_missing_structure_is_reported_as_failure(tmp_path):
    row = {'PDB': 'missing', 'Receptor Chains': 'A', 'Ligand Chains': 'B',
           'paths': 'missing.pdb', 'affinity': '1'}
    table = tmp_path / 'table.csv'
    pd.DataFrame([row]).to_csv(table, index=False)
    output = tmp_path / 'out'
    assert main(['--table', str(table), '--data-root', str(tmp_path),
                 '--output-dir', str(output), '--mode', 'standard', '--workers', '1']) == 1
    report = json.loads(next(output.glob('graph_report_*.json')).read_text())
    assert report['summary']['error'] == 1
    assert 'FileNotFoundError' in report['results'][0]['error']
    assert not list(output.glob('*.pkl'))


def test_random_mutations_do_not_depend_on_worker_count(tmp_path):
    rows = []
    for name in ('a', 'b'):
        _write_pdb(tmp_path / f'{name}.pdb')
        rows.append({'PDB': name, 'Receptor Chains': 'A', 'Ligand Chains': 'B',
                     'paths': f'{name}.pdb'})
    table = tmp_path / 'table.csv'
    pd.DataFrame(rows).to_csv(table, index=False)
    for workers in (1, 2):
        assert main(['--table', str(table), '--data-root', str(tmp_path),
                     '--output-dir', str(tmp_path / str(workers)), '--mode', 'random-mut',
                     '--num-mutations', '1', '--workers', str(workers)]) == 0
    for name in ('a', 'b'):
        first = _load(tmp_path / '1' / f'{name}_mut.pkl')
        second = _load(tmp_path / '2' / f'{name}_mut.pkl')
        assert first.mut_info == second.mut_info
        assert torch.equal(first.protein_graph['receptor'].x, second.protein_graph['receptor'].x)


def test_esm_enrichment_uses_graph_sequences_and_rejects_nonbase_graph(tmp_path):
    root = tmp_path / 'data'
    (root / 'PDB').mkdir(parents=True)
    _write_pdb(root / 'PDB' / 'wt.pdb')
    row = {'PDB': 'WT', 'Receptor Chains': 'A', 'Ligand Chains': 'B',
           'paths': 'PDB/wt.pdb', 'affinity': '1.0'}
    table = tmp_path / 'table.csv'
    pd.DataFrame([row]).to_csv(table, index=False)
    out = tmp_path / 'out'
    assert main(['--table', str(table), '--data-root', str(root), '--output-dir', str(out),
                 '--mode', 'random-mut', '--num-mutations', '1', '--workers', '1']) == 0
    graph = _load(out / 'wt_mut.pkl')
    tails = {part: graph.protein_graph[part].x[:, 20:].clone()
             for part in ('receptor', 'ligand')}

    class FakeEmbedder:
        def __init__(self):
            self.sequences = []

        def embed(self, sequence):
            self.sequences.append(sequence)
            return torch.ones((len(sequence), 1280))

    embedder = FakeEmbedder()
    enrich_graph(graph, embedder)
    for part, sequence in zip(('receptor', 'ligand'), embedder.sequences):
        assert sequence == ''.join(graph.AA_df.loc[graph.AA_df.chain_type == part, 'res_letter'])
        assert graph.protein_graph[part].x.shape == (3, 1285)
        assert torch.equal(graph.protein_graph[part].x[:, 1280:], tails[part])
    with pytest.raises(ValueError, match='25-dimensional base'):
        enrich_graph(graph, embedder)


def test_esm_cli_preserves_input_and_reports_existing_outputs(tmp_path, monkeypatch):
    graph_dir = tmp_path / 'base'
    graph_dir.mkdir()
    _write_pdb(tmp_path / 'wt.pdb')
    table = tmp_path / 'table.csv'
    pd.DataFrame([{'PDB': 'WT', 'Receptor Chains': 'A', 'Ligand Chains': 'B',
                   'paths': 'wt.pdb', 'affinity': '2'}]).to_csv(table, index=False)
    assert main(['--table', str(table), '--data-root', str(tmp_path),
                 '--output-dir', str(graph_dir), '--mode', 'standard', '--workers', '1']) == 0

    class FakeEmbedder:
        def __init__(self, dim, device):
            self.dim = dim

        def embed(self, sequence):
            return torch.ones((len(sequence), self.dim))

    monkeypatch.setattr(add_esm_to_graphs, 'EsmEmbedder', FakeEmbedder)
    output = tmp_path / 'esm'
    args = ['--input-dir', str(graph_dir), '--output-dir', str(output), '--device', 'cpu']
    assert add_esm_to_graphs.main(args) == 0
    assert _load(graph_dir / 'wt.pkl').protein_graph['receptor'].x.shape[1] == 25
    assert _load(output / 'wt.pkl').protein_graph['receptor'].x.shape[1] == 1285
    assert add_esm_to_graphs.main(args) == 1
    assert add_esm_to_graphs.main(args + ['--skip-existing']) == 0
