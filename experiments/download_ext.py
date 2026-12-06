"""
下載課程未附圖的 15 個官方電路初始 AIG，另存於 openabc_data_ext/(課程資料不動)。

來源：OpenABC-D, Zenodo DOI 10.5281/zenodo.6399454, OPENABC2_DATASET.zip，
成員 OPENABC2_DATASET/processed/<design>_syn0_step0.pt.zip。以 HTTP Range 只取這 15 個檔(約 3.7 MB)。
標籤(1500 條流程的結果)本來就在課程附的 synthesisStatistics.pickle 中，不需下載。
寫出：raw/*.pt.zip、design_graphs_ext.pt(與課程 design_graphs.pt 同格式)、manifest.json(大小與 sha256)。

需要選用依賴：uv sync --group rebuild，然後 uv run python -m experiments.download_ext
"""
import hashlib
import json
import shutil
from pathlib import Path

import torch

from dataset_tools.prepare_data import PROJECT_ROOT, _load_data_object, validate_edge_types

URL = 'https://zenodo.org/records/6399454/files/OPENABC2_DATASET.zip?download=1'
DOI = '10.5281/zenodo.6399454'
EXT_DIR = PROJECT_ROOT / 'openabc_data_ext'
CACHE = EXT_DIR / 'design_graphs_ext.pt'
DESIGNS = ['Rocket_csr', 'Rocket_full', 'Rocket_muldiv', 'aes_ncsu', 'or1200', 'or1200_cpu', 'or1200_fpu',
           'or1200_multmac', 'picorv32_large', 'picorv32_small', 'picorv32_typical', 's35932', 's38417',
           's38584', 'xbar']


def download() -> list[dict]:
    from remotezip import RemoteZip
    raw = EXT_DIR / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    entries = []
    with RemoteZip(URL) as z:
        for d in DESIGNS:
            member = f'OPENABC2_DATASET/processed/{d}_syn0_step0.pt.zip'
            path = raw / Path(member).name
            size = z.getinfo(member).file_size
            if not (path.exists() and path.stat().st_size == size):
                with z.open(member) as src, open(path, 'wb') as dst:
                    shutil.copyfileobj(src, dst)
            assert path.stat().st_size == size, d
            entries.append({'design': d, 'member': member, 'bytes': size,
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            print(f'[ext] {d:17s} {size / 1e6:6.2f} MB', flush=True)
    return entries


def extract(entries: list[dict]) -> dict:
    graphs = {}
    for e in entries:
        attrs = vars(_load_data_object(EXT_DIR / 'raw' / Path(e['member']).name))
        attrs = dict(attrs['_store']) if '_store' in attrs else attrs  # 新版 PyG 把屬性放在 _store
        g = {k: attrs[src].to(torch.long).contiguous() for k, src in
             [('node_type', 'node_type'), ('ninv', 'num_inverted_predecessors'),
              ('edge_index', 'edge_index'), ('edge_type', 'edge_type')]}
        assert list(attrs['desName'])[0] == e['design'] and int(list(attrs['stepID'])[0]) == 0, e['design']
        assert int(g['edge_index'].max()) < g['node_type'].numel(), e['design']
        validate_edge_types(g)
        e.update(nodes=int(g['node_type'].numel()), edges=int(g['edge_index'].size(1)))
        graphs[e['design']] = g
    return graphs


def load_ext_graphs() -> dict:
    if not CACHE.exists():
        raise FileNotFoundError(f'{CACHE} missing; run: uv run python -m experiments.download_ext')
    return torch.load(CACHE, weights_only=False)


def main() -> None:
    entries = download()
    graphs = extract(entries)
    torch.save(graphs, CACHE)
    (EXT_DIR / 'manifest.json').write_text(json.dumps(
        {'source': 'OpenABC-D (Chowdhury et al., 2021)', 'doi': DOI, 'url': URL,
         'license': 'as stated on the Zenodo record', 'preprocessing': 'same fields as dataset_tools/prepare_data.py',
         'files': entries}, indent=1))
    print(f'[ext] wrote {CACHE} ({len(graphs)} designs)')


if __name__ == '__main__':
    main()
