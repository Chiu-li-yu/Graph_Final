"""Check the shipped PDF and its audit still match the editable sources."""
import hashlib
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def test_pdf_sources_audit_and_administrative_dates():
    docs = ROOT/'docs'
    stem = 'graph-final-project-readme'
    report = json.loads((docs/(stem+'.pdf.audit.json')).read_text())
    config = json.loads((docs/'summary.json').read_text())
    for key, path in [('source_sha256', docs/(stem+'.tex')), ('config_sha256', docs/'summary.json'),
                      ('pdf_sha256', docs/(stem+'.pdf'))]:
        assert report[key] == hashlib.sha256(path.read_bytes()).hexdigest()
    for relative, digest in report.get('assets_sha256', {}).items():
        assert digest == hashlib.sha256((docs/relative).read_bytes()).hexdigest()
    assert not report['issues'] and report['minimum_text_pt'] >= 14
    doc = pymupdf.open(docs/(stem+'.pdf'))
    assert len(doc) == config['expected_pages'] == 7
    text = ''.join(page.get_text() for page in doc)
    for value in ['2026/12/23', '2026/12/24', '2026/12/31', 'NotebookLM',
                  'python train.py --split set1 --model gcn --seed 1']:
        assert value in text
    compact = re.sub(r'\s+', '', text)
    assert '2026/11/30' not in compact
    for value in ['程式實作20分', '書面報告20分', '展示與問答60分', '由組長', 'group_members.txt']:
        assert value in compact
    for page in doc:
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    if span['text'].strip():
                        assert span['size'] >= 14
