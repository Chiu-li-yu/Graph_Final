"""Per-edge inversion flags retain official receiving-node-first ordering."""
import pytest
import torch
from prepare_data import load_design_graphs, validate_edge_types
import prepare_data


def test_all_supplied_graphs_have_aligned_inversion_flags():
    graphs = load_design_graphs()
    assert len(graphs) == 27
    for graph in graphs.values():
        validate_edge_types(graph)
    assert sum(int(g['edge_type'].sum()) for g in graphs.values()) == 982162


def test_invalid_or_misaligned_flags_are_rejected():
    graph = {'edge_index': torch.tensor([[2, 2, 3], [0, 1, 2]]),
             'ninv': torch.tensor([0, 0, 1, 0]), 'edge_type': torch.tensor([0, 1, 0])}
    validate_edge_types(graph)
    for flags in [torch.tensor([0, 1]), torch.tensor([0, 2, 0]), torch.tensor([0, 0, 1])]:
        with pytest.raises(ValueError):
            validate_edge_types({**graph, 'edge_type': flags})


def test_old_cache_is_rebuilt_instead_of_silently_omitting_flags(tmp_path, monkeypatch):
    path = tmp_path / 'graphs.pt'
    torch.save({'example': {'node_type': torch.tensor([0])}}, path)
    upgraded = {'example': {'edge_type': torch.tensor([1])}}
    monkeypatch.setattr(prepare_data, 'CACHE_FILE', path)
    monkeypatch.setattr(prepare_data, 'extract_design_graphs', lambda verify: upgraded)
    assert torch.equal(load_design_graphs()['example']['edge_type'], torch.tensor([1]))
