import json
import pickle
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import HeteroData

from GraPPI import resolve_encoder_config, resolve_head_path
from utils.SSL_modules import SSL_train_module
from utils.Training_modules.classifier_data_loader import (
    load_classifier_data_from_split,
    load_classifier_single_split,
    validate_classifier_seen,
)
from utils.Training_modules.common_utils import (
    load_cv_split_indices,
    load_sttgs_from_dir,
    split_indices_from_records,
)
from utils.inference_utils import resolve_inputs


def test_graph_loader_uses_stable_filename_order(tmp_path, monkeypatch):
    for name in ('c', 'a', 'b'):
        with (tmp_path / f'{name}.pkl').open('wb') as fh:
            pickle.dump(name, fh)
    monkeypatch.setattr(
        'utils.Training_modules.common_utils.os.listdir',
        lambda _: ['c.pkl', 'a.pkl', 'b.pkl'],
    )
    assert list(load_sttgs_from_dir(str(tmp_path))) == ['a', 'b', 'c']


def test_ssl_replay_records_source_seed_not_new_run_seed(tmp_path, monkeypatch):
    source = tmp_path / 'old_split.json'
    source.write_text(json.dumps({
        'split_seed': 17, 'train_names': ['b'], 'val_names': ['a'],
    }))
    config = {
        'data': {'pdb_root': str(tmp_path), 'dist': '8', 'embedding_type': 'base',
                 'split_seed': 42},
        'ssl': {'num_layers': 1, 'hidden_dim_power': 5, 'strategy_type': 'dynamic',
                'save_dir': str(tmp_path), 'edge_mask_ratio': 0.1,
                'min_interface_edges': 0, 'batch_size': 1, 'negative_ratio': 1,
                'split_path': str(source)},
    }
    graphs = {name: SimpleNamespace(protein_graph=object()) for name in ('a', 'b')}
    monkeypatch.setattr(SSL_train_module, 'load_sttgs_from_dir', lambda _: graphs)
    monkeypatch.setattr(SSL_train_module, 'filter_samples_for_ssl', lambda x, **_: x)

    def stop_after_saving(**kwargs):
        raise RuntimeError('stop after split')

    monkeypatch.setattr(SSL_train_module, 'get_ssl_train_loader', stop_after_saving)
    with pytest.raises(RuntimeError, match='stop after split'):
        SSL_train_module.run_ssl_pretraining(config, torch.device('cpu'))
    saved = json.loads((tmp_path / '1layers_5hdim' / 'ssl_train_val_split.json').read_text())
    assert saved['split_seed'] == 17
    assert saved['run_seed'] == 42
    assert saved['source_split'] == str(source)
    assert saved['train_names'] == ['b']


def test_saved_folds_replay_original_order_independent_of_input_order(tmp_path):
    manifest = {
        'fold_1': {'train': [['b', 2], ['a', 1]], 'val': [['c', 3]]},
        'fold_2': {'train': [['c', 3]], 'val': [['a', 1], ['b', 2]]},
    }
    path = tmp_path / 'splits.json'
    path.write_text(json.dumps(manifest))
    for names in (['a', 'b', 'c'], ['c', 'a', 'b']):
        values = {'a': 1, 'b': 2, 'c': 3}
        folds = load_cv_split_indices(path, names, 2, [values[n] for n in names])
        assert [[names[i] for i in indices] for indices in folds[0]] == [['b', 'a'], ['c']]
        assert [[names[i] for i in indices] for indices in folds[1]] == [['c'], ['a', 'b']]


@pytest.mark.parametrize(
    ('records', 'names', 'labels', 'message'),
    [
        ({'train': ['a'], 'val': ['a']}, ['a', 'b'], None, 'Duplicate'),
        ({'train': ['a'], 'val': ['c']}, ['a', 'b'], None, 'missing'),
        ({'train': ['a'], 'val': []}, ['a', 'b'], None, 'absent'),
        ({'train': [['a', 5]], 'val': ['b']}, ['a', 'b'], [1, 2], 'label'),
    ],
)
def test_saved_split_rejects_mismatched_data(records, names, labels, message):
    with pytest.raises(ValueError, match=message):
        split_indices_from_records(records, names, labels)


def _write_graph(root, directory, name):
    path = root / directory
    path.mkdir(parents=True, exist_ok=True)
    graph = HeteroData()
    graph['receptor'].x = torch.ones((5, 1))
    graph['ligand'].x = torch.ones((5, 1))
    graph['receptor', 'receptor_ligand', 'ligand'].edge_index = torch.tensor(
        [[0, 1, 2], [0, 1, 2]]
    )
    with (path / f'{name}.pkl').open('wb') as fh:
        pickle.dump(SimpleNamespace(protein_graph=graph), fh)


def test_classifier_replay_loads_saved_pool_not_new_random_selection(tmp_path):
    for directory, name in (
        ('pos_sthg_8A', 'pos1'),
        ('pos_sthg_8A', 'pos2'),
        ('swapped_sthg_8A', 'swap'),
        ('random_mut_sthg_8A', 'rand'),
        ('preppi_sthg_8A', 'unused'),
    ):
        _write_graph(tmp_path, directory, name)
    manifest = {
        'fold_1': {
            'train': [['pos2', 1, 0], ['rand', 0, 0]],
            'val': [['swap', 0, 0], ['pos1', 1, 1]],
        },
        'fold_2': {
            'train': [['pos1', 1, 1], ['swap', 0, 0]],
            'val': [['rand', 0, 0], ['pos2', 1, 0]],
        },
    }
    path = tmp_path / 'folds.json'
    path.write_text(json.dumps(manifest))
    config = {'pdb_root': str(tmp_path), 'dist': '8', 'embedding_type': 'base'}
    graphs, labels = load_classifier_data_from_split(config, str(path), n_folds=2)
    assert set(graphs) == {'pos1', 'pos2', 'swap', 'rand'}
    names = list(graphs)
    folds = load_cv_split_indices(path, names, 2, [labels[n] for n in names])
    assert [names[i] for i in folds[0][0]] == ['pos2', 'rand']
    validate_classifier_seen(path, {'pos1': True, 'pos2': False, 'swap': False, 'rand': False}, 'global')
    with pytest.raises(ValueError, match='seen/unseen'):
        validate_classifier_seen(path, dict.fromkeys(names, False), 'global')
    with pytest.raises(ValueError, match='fixed_pos'):
        validate_classifier_seen(path, {'pos1': True, 'pos2': False, 'swap': False, 'rand': False}, 'fixed_pos')

    single = tmp_path / 'single.json'
    single.write_text(json.dumps({'train': [['rand', 0], ['pos1', 1]],
                                  'test': [['pos2', 1], ['swap', 0]]}))
    train, test, _, _ = load_classifier_single_split(config, str(single))
    assert list(train) == ['rand', 'pos1']
    assert list(test) == ['pos2', 'swap']


def test_classifier_replay_rejects_missing_graph(tmp_path):
    manifest = {'train': [['missing', 1]], 'test': []}
    path = tmp_path / 'single.json'
    path.write_text(json.dumps(manifest))
    config = {'pdb_root': str(tmp_path), 'dist': '8', 'embedding_type': 'base'}
    with pytest.raises(ValueError, match='exactly one graph'):
        load_classifier_single_split(config, str(path))


def test_inference_preserves_input_csv_order_and_supports_custom_model_root(tmp_path):
    pdbs = tmp_path / 'pdbs'
    pdbs.mkdir()
    for name in ('a.pdb', 'b.pdb'):
        (pdbs / name).touch()
    csv = tmp_path / 'chains.csv'
    csv.write_text('pdb_file,chains\nb.pdb,"A,B"\na.pdb,"A,B"\n')
    assert [e['name'] for e in resolve_inputs(str(pdbs), str(csv))] == ['b', 'a']

    root = tmp_path / 'models'
    encoder = root / '2layers_10hdim_esm'
    encoder.mkdir(parents=True)
    (encoder / 'ssl_edge_best.pt').touch()
    (encoder / 'ssl_edge_config.json').write_text(json.dumps({
        'num_layers': 2, 'hidden_dim_power': 10, 'embedding_type': 'esm',
    }))
    heads = root / '2layers_10hdim_esm_jkmean'
    heads.mkdir()
    (heads / 'disc_binder_jkmean_fold2_best.pt').touch()
    (heads / 'disc_binder_jkmean_5fold_summary.json').write_text(json.dumps({
        'fold_val_score': {'fold_1': 0.1, 'fold_2': 0.9},
    }))
    args = Namespace(encoder_config_path=None, task_model_config_path=None,
                     emb_type='esm', model_root=str(root))
    config = resolve_encoder_config(args, 'bind_score')
    assert config['checkpoint_path'] == str(encoder / 'ssl_edge_best.pt')
    assert resolve_head_path(args, 'bind_score', config) == str(
        heads / 'disc_binder_jkmean_fold2_best.pt'
    )
