"""Read one sample, inspect its graph, and demonstrate MSE; no model training."""
import argparse
import json
import numpy as np
if __package__:
    from .data import build_split, load_recipe_table, load_synthesis_statistics
    from .prepare_data import load_design_graphs
    from .metrics import mse
else:
    from data import build_split, load_recipe_table, load_synthesis_statistics
    from prepare_data import load_design_graphs
    from metrics import mse



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['set1','set2'], default='set1')
    args = parser.parse_args(argv)
    data = build_split(args.split, load_synthesis_statistics())
    graphs, recipes = load_design_graphs(), load_recipe_table()
    design = data.designs[int(data.train_design[0])]
    syn_id = int(data.train_syn[0])
    print(json.dumps({'split':args.split, 'design':design, 'syn_id':syn_id,
        'operation_codes':recipes[syn_id].tolist(), 'label':float(data.train_y[0]),
        'graph_shapes':{k:list(v.shape) for k,v in graphs[design].items()}}, indent=2))
    # Arithmetic example only; these are not model or dataset results.
    print('MSE arithmetic example:', mse(np.array([.8]), np.array([1.])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
