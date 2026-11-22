"""Protocol regression tests; no student model/training/evaluation solutions."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

import train
import models
import summarize
from protocol import MODELS, SPLITS, SEEDS, PROTOCOL_VERSION, NORMALIZATION, OPTIMIZATION

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def splits():
    stats = train.load_synthesis_statistics()
    return {name: train.build_split(name, stats) for name in SPLITS}


def test_real_split_groups_and_normalization(splits):
    stats = train.load_synthesis_statistics()
    for split, d in splits.items():
        pairs = lambda role: set(zip(getattr(d, role + '_design').tolist(), getattr(d, role + '_syn').tolist()))
        assert not (pairs('train') & pairs('val') or pairs('train') & pairs('test') or pairs('val') & pairs('test'))
        assert len(d.test_y) == 13500
        if split == 'set1':
            assert (len(d.train_y), len(d.val_y)) == (24300, 2700)
            assert not set(d.train_syn.tolist()) & set(d.val_syn.tolist())
            assert not set(d.test_syn.tolist()) & (set(d.train_syn.tolist()) | set(d.val_syn.tolist()))
        else:
            assert (len(d.train_y), len(d.val_y)) == (21000, 6000)
            groups = [set(getattr(d, r + '_design').tolist()) for r in ('train', 'val', 'test')]
            assert list(map(len, groups)) == [14, 4, 9]
            assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        for role in ('train', 'val', 'test'):
            ids, syns, target = (getattr(d, role + suffix) for suffix in ('_design', '_syn', '_y'))
            values = torch.tensor(stats[d.designs[int(ids[0])]][0], dtype=torch.float64)
            expected = (values[int(syns[0])] - values.mean()) / values.std(correction=0)
            assert float(target[0]) == pytest.approx(float(expected), abs=1e-6)
        train.set_seeds(999)
        rebuilt = train.build_split(split, stats)
        assert rebuilt.manifest == d.manifest
        assert torch.equal(rebuilt.val_syn, d.val_syn)


def test_smoke_is_labeled_and_invalid_limit_rejected(monkeypatch, splits):
    monkeypatch.setenv('OPENABC_SMOKE_LIMIT', '10')
    d = train.apply_smoke_limit(splits['set2'])
    assert len(d.train_y) == 10 and len(d.val_y) == 500
    assert d.manifest['smoke_limit'] == 10
    assert torch.equal(d.test_y, splits['set2'].test_y)
    monkeypatch.setenv('OPENABC_SMOKE_LIMIT', '0')
    with pytest.raises(ValueError): train.apply_smoke_limit(splits['set1'])


class Probe(torch.nn.Module):
    """Tiny BN/index probe, not a GNN or an assignment model."""
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))
        self.norm = torch.nn.BatchNorm1d(1)
        self.seen = []

    def encode_graph(self, node_type, ninv, edge_index, batch):
        self.seen.extend(node_type.tolist())
        x = self.norm(node_type.float().unsqueeze(-1)) * self.scale
        return torch.stack([x[batch == i].mean(0) for i in range(int(batch.max()) + 1)])


def tiny_data():
    ids = torch.tensor([0, 2])
    empty = torch.tensor([], dtype=torch.long)
    d = train.SplitTensors(['a', 'b', 'c'], ids, ids, ids.float(),
        torch.tensor([1]), torch.tensor([0]), torch.tensor([0.]),
        empty, empty, empty.float())
    store = {name: {'node_type': torch.tensor([i * 100 + 1, i * 100 + 3]),
                    'ninv': torch.zeros(2, dtype=torch.long),
                    'edge_index': torch.tensor([[0], [1]])} for i, name in enumerate(d.designs)}
    return d, store


def test_encoding_excludes_heldout_and_preserves_indices_gradients():
    d, store = tiny_data()
    model = Probe().train()
    scoped = train.graph_store_for(store, d, d.train_design)
    out = train.encode_split_designs(model, scoped, d, d.train_design, torch.device('cpu'), 1, True)
    assert model.seen == [1, 3, 201, 203]
    assert out.shape == (3, 1) and out[1].item() == 0
    assert model.norm.running_mean.item() == pytest.approx(10.2)
    out[2].sum().backward()
    assert model.scale.grad is not None and abs(model.scale.grad.item()) > 0.5
    assert model.norm.num_batches_tracked.item() == 1
    with pytest.raises(ValueError, match='held-out'):
        train.encode_split_designs(model, store, d, d.val_design, torch.device('cpu'), 1, True)
    with pytest.raises(ValueError, match='outside'):
        train.encode_designs(model, scoped, d.designs, torch.device('cpu'), 1, True)
    before = model.norm.running_mean.clone()
    model.eval()
    evaluated = train.encode_split_designs(model, store, d, d.val_design, torch.device('cpu'), 1, False)
    assert not evaluated.requires_grad
    assert torch.equal(before, model.norm.running_mean)
    with pytest.raises(ValueError, match='eval'):
        train.encode_split_designs(model.train(), store, d, d.val_design, torch.device('cpu'), 1, False)


def test_student_todos_remain_unimplemented():
    expected = {'train.py': 2, 'models.py': 12}
    for name, count in expected.items():
        tree = ast.parse((ROOT / 'openabc_gnn' / name).read_text())
        raises = [n for n in ast.walk(tree) if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)
                  and isinstance(n.exc.func, ast.Name) and n.exc.func.id == 'NotImplementedError']
        assert len(raises) == count
    with pytest.raises(NotImplementedError): models.build_model('mlp')
    with pytest.raises(NotImplementedError): train.train_epoch(None, None, {}, None, None, None, 1, False)


@pytest.fixture
def complete_results(tmp_path):
    for split in SPLITS:
        manifest = {'protocol_version': PROTOCOL_VERSION, 'split': split}
        for model in MODELS:
            for seed in SEEDS:
                stem = f'{split}_{model}_seed{seed}'
                record = dict(split=split, model=model, seed=seed, protocol_version=PROTOCOL_VERSION,
                    normalization=NORMALIZATION, optimization=OPTIMIZATION, smoke=False,
                    manifest=manifest, manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                    test_mse=0.1 * seed, test_mae=0.2, test_r2=0.8, val_mse=0.2,
                    elapsed_sec=1., null_baseline_mse=1., config={'seed': seed, 'epochs': 80},
                    source_sha256={'models.py': 'test-only'}, graph_cache_sha256='test-only',
                    versions={'torch': 'test-only'}, device='cpu', checkpoint=stem+'.best.pt', predictions=stem+'.predictions.csv')
                (tmp_path / (stem+'.json')).write_text(json.dumps(record))
                (tmp_path / record['checkpoint']).touch()
                (tmp_path / record['predictions']).touch()
    return tmp_path


def test_formal_summary_has_worst_seed(complete_results):
    grouped = summarize.load_runs(complete_results)
    text = summarize.build_document(grouped)
    assert '0.3000（seed 3）' in text
    assert summarize.main(['--results-dir', str(complete_results)]) == 0


@pytest.mark.parametrize('mutation', ['smoke', 'protocol', 'manifest', 'config', 'source', 'nan', 'duplicate', 'missing', 'artifact'])
def test_summary_refuses_invalid_runs(complete_results, mutation):
    p = complete_results / 'set1_gcn_seed1.json'
    r = json.loads(p.read_text())
    if mutation == 'smoke': r['smoke'] = True
    elif mutation == 'protocol': r['protocol_version'] = 'course-v1.0'
    elif mutation == 'manifest': r['manifest']['changed'] = True
    elif mutation == 'config': r['config']['epochs'] = 81
    elif mutation == 'source': r['source_sha256']['models.py'] = 'other experiment'
    elif mutation == 'nan': r['test_mse'] = float('nan')
    elif mutation == 'duplicate': (complete_results / 'duplicate.json').write_text(json.dumps(r))
    elif mutation == 'missing': p.unlink()
    elif mutation == 'artifact': (complete_results / r['checkpoint']).unlink()
    if mutation != 'missing': p.write_text(json.dumps(r))
    assert summarize.main(['--results-dir', str(complete_results)]) == 1
    assert not (complete_results / 'summary.md').exists()


@pytest.mark.parametrize('parallel', ['1', '3'])
def test_sweep_child_failure_is_nonzero(tmp_path, parallel):
    fake = tmp_path / 'fake-python'
    marker = tmp_path / 'summarized'
    fake.write_text('#!/bin/sh\nif [ "$1" = summarize.py ]; then touch "'+str(marker)+'"; exit 0; fi\nexit 7\n')
    fake.chmod(0o755)
    env = dict(os.environ, PYTHON=str(fake), PARALLEL=parallel, RESULTS_DIR=str(tmp_path/'results'))
    env.pop('OPENABC_SMOKE_LIMIT', None)
    proc = subprocess.run(['bash', str(ROOT/'openabc_gnn/run_all.sh')], env=env, capture_output=True, text=True)
    assert proc.returncode != 0 and 'child failed' in proc.stderr
    assert not marker.exists()


def test_metrics_reject_broadcast_and_nonfinite():
    with pytest.raises(ValueError): train.metrics(torch.ones(2, 1), torch.ones(2))
    with pytest.raises(ValueError): train.metrics(torch.tensor([float('nan')]), torch.ones(1))


def test_main_isolates_stores_and_restores_checkpoint(monkeypatch, tmp_path, splits):
    # Test the provided runner using a scalar probe. This is not a train/evaluate solution.
    model = torch.nn.Linear(1, 1, bias=False)
    d = splits['set2']
    seen = []
    epochs = [0]
    monkeypatch.setattr(train, 'build_model', lambda kind: model)
    monkeypatch.setattr(train, 'load_design_graphs', lambda: {name: {} for name in d.designs})
    def epoch(m, optimizer, store, data, *args):
        assert set(store) == set(d.manifest['train_designs'])
        m.train()
        optimizer.zero_grad()
        optimizer.step()
        epochs[0] += 1
        with torch.no_grad(): m.weight.fill_(float(epochs[0]))
        return 1.
    def evaluation(m, store, data, design_idx, syn_idx, target, *args):
        assert not m.training
        role = 'val' if design_idx is data.val_design else 'test'
        assert set(store) == set(d.manifest[role+'_designs'])
        seen.append(role)
        if role == 'test':
            assert m.weight.item() == 1.  # best epoch restored, not final epoch 2
        prediction = target + (0.5 if epochs[0] == 1 or role == 'test' else 2.)
        return prediction, target
    monkeypatch.setattr(train, 'train_epoch', epoch)
    monkeypatch.setattr(train, 'evaluate', evaluation)
    assert train.main(['--model','gcn','--split','set2','--epochs','2','--eval-every','1','--outdir',str(tmp_path)]) == 0
    assert seen == ['val', 'val', 'test']
    record = json.loads((tmp_path/'set2_gcn_seed1.json').read_text())
    assert len(record['per_design']) == 9 and record['smoke'] is False
    ckpt = torch.load(tmp_path/record['checkpoint'], weights_only=False)
    assert ckpt['best_epoch'] == 1 and ckpt['metadata']['protocol_version'] == PROTOCOL_VERSION
    assert sum(1 for _ in (tmp_path/record['predictions']).open()) == 13501


def test_main_rejects_wrong_optimizer_frequency(monkeypatch, tmp_path):
    monkeypatch.setattr(train, 'build_model', lambda kind: torch.nn.Linear(1, 1))
    monkeypatch.setattr(train, 'train_epoch', lambda *args: 1.)
    with pytest.raises(ValueError, match='exactly one'):
        train.main(['--model','mlp','--split','set1','--epochs','1','--outdir',str(tmp_path)])


@pytest.mark.parametrize('parallel', ['1', '3'])
def test_sweep_success_runs_every_job_and_summarizes(tmp_path, parallel):
    fake = tmp_path / 'fake-python'
    marker = tmp_path / 'commands'
    fake.write_text('#!/bin/sh\necho "$*" >> "'+str(marker)+'"\nexit 0\n')
    fake.chmod(0o755)
    env = dict(os.environ, PYTHON=str(fake), PARALLEL=parallel, RESULTS_DIR=str(tmp_path/'results'))
    env.pop('OPENABC_SMOKE_LIMIT', None)
    proc = subprocess.run(['/bin/bash', str(ROOT/'openabc_gnn/run_all.sh')], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    commands = marker.read_text().splitlines()
    assert len(commands) == 25
    assert commands[-1].startswith('summarize.py --results-dir')
    assert len({line for line in commands if line.startswith('train.py')}) == 24


def test_graph_cache_and_manifest_agree_with_published_file():
    from check_data import inspect_data
    actual = inspect_data()
    published = json.loads((ROOT/'docs/protocol_manifest.json').read_text())
    assert actual == published
