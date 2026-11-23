"""Validate supplied tensors/splits without training a model."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

if __package__:
    from .prepare_data import CACHE_FILE, load_design_graphs, validate_edge_types
    from .data import build_split, load_recipe_table, load_synthesis_statistics, validate_split_tables
else:
    from prepare_data import CACHE_FILE, load_design_graphs, validate_edge_types
    from data import build_split, load_recipe_table, load_synthesis_statistics, validate_split_tables



def inspect_data():
    graphs = load_design_graphs()
    recipe = load_recipe_table()
    stats = load_synthesis_statistics()
    for name, graph in graphs.items():
        node, ninv, edges = (graph[k] for k in ('node_type', 'ninv', 'edge_index'))
        if node.ndim != 1 or ninv.shape != node.shape or not node.numel():
            raise ValueError(f'{name}: invalid node features')
        if not all(t.dtype == torch.long for t in (node, ninv, edges)):
            raise ValueError(f'{name}: features and indices must be int64')
        if not bool(((node >= 0) & (node < 3)).all() and ((ninv >= 0) & (ninv < 3)).all()):
            raise ValueError(f'{name}: invalid categorical input')
        if edges.ndim != 2 or edges.size(0) != 2 or (edges.numel() and (edges.min() < 0 or edges.max() >= node.numel())):
            raise ValueError(f'{name}: invalid edge indices')
        validate_edge_types(graph)
    manifests = {}
    for split in ('set1', 'set2'):
        data = build_split(split, stats)
        if set(data.designs) != set(graphs):
            raise ValueError(f'{split}: graph cache differs from required designs')
        validate_split_tables(data, stats)
        manifests[split] = data.manifest
    return {
        'graph_count': len(graphs),
        'total_edges': sum(g['edge_type'].numel() for g in graphs.values()),
        'inverted_edges': sum(int(g['edge_type'].sum()) for g in graphs.values()),
        'total_nodes': sum(g['node_type'].numel() for g in graphs.values()),
        'largest_graph_nodes': max(g['node_type'].numel() for g in graphs.values()),
        'graph_cache_sha256': hashlib.sha256(CACHE_FILE.read_bytes()).hexdigest(),
        'recipe_shape': list(recipe.shape),
        'splits': manifests,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    report = inspect_data()
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
