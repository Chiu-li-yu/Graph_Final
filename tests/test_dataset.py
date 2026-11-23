"""Fixed samples, labels, CSVs, and arithmetic; no model implementation."""
import numpy as np
import pytest
import torch
from data import build_split, load_synthesis_statistics, load_recipe_table, validate_split_tables
from metrics import mse
from export_splits import export_splits


@pytest.fixture(scope='module')
def stats():
    return load_synthesis_statistics()


@pytest.mark.parametrize('split,sizes',[('set1',(24300,2700,13500)),('set2',(21000,6000,13500))])
def test_fixed_partitions_and_targets(stats,split,sizes):
    d=build_split(split,stats)
    assert tuple(len(getattr(d,role+'_y')) for role in ['train','val','test'])==sizes
    pairs=[set(zip(getattr(d,r+'_design').tolist(),getattr(d,r+'_syn').tolist())) for r in ['train','val','test']]
    assert not(pairs[0]&pairs[1] or pairs[0]&pairs[2] or pairs[1]&pairs[2])
    groups=[set(getattr(d,r+('_syn' if split=='set1' else '_design')).tolist()) for r in ['train','val','test']]
    assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    for role in ['train','val','test']:
        design=d.designs[int(getattr(d,role+'_design')[0])]
        syn=int(getattr(d,role+'_syn')[0])
        counts=np.asarray(stats[design][0],dtype=float)
        expected=(counts[syn]-counts.mean())/(counts.std() or 1)
        assert float(getattr(d,role+'_y')[0])==pytest.approx(expected,abs=1e-6)
    np.random.seed(999)
    assert build_split(split,stats).manifest==d.manifest
    validate_split_tables(d,stats)


def test_export_roundtrip_and_tampering(stats,tmp_path):
    import pandas as pd
    export_splits(tmp_path)
    d=build_split('set1',stats)
    validate_split_tables(d,stats,tmp_path)
    path=tmp_path/'set1'/'train.csv'
    frame=pd.read_csv(path);frame.loc[0,'and_count']+=1;frame.to_csv(path,index=False)
    with pytest.raises(ValueError):validate_split_tables(d,stats,tmp_path)


def test_mse_and_recipe_shapes():
    table=load_recipe_table()
    assert table.shape==(1500,20) and table.dtype==torch.long
    assert mse([.8],[1.])==pytest.approx(.04)
    for predictions,labels in [([[1]],[1]),([1],[1,2]),([],[]),([float('nan')],[1])]:
        with pytest.raises(ValueError):mse(predictions,labels)
