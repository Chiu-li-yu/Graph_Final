#!/usr/bin/env python3
"""Rebuild the A4 XeLaTeX specification; audit with course creator before publish.

The course creator export CLI accepts PPTX only. This existing document is
XeLaTeX, so reuse its audit_pdf() on the compiled PDF rather than converting
this specification into a slide deck. Fonts/page count are specified in advance.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skill-dir', type=Path, default=Path(os.environ.get(
        'COURSE_CREATOR_SKILL', str(Path.home()/'.config/opencode/skills/course-creator'))))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    config = json.loads((here/'summary.json').read_text())
    audit_source = args.skill_dir/'scripts/export_pdf.py'
    if not audit_source.is_file():
        parser.error('course creator scripts/export_pdf.py missing; set COURSE_CREATOR_SKILL')
    spec = importlib.util.spec_from_file_location('course_pdf_export', audit_source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = shutil.which('xelatex')
    if not engine:
        parser.error('XeLaTeX is required')
    stem = 'graph-final-project-readme'
    asset_paths = ['figures/aig-example-imagegen.png', 'figures/aig-example-imagegen-prompt.md',
                   'figures/aig-example-imagegen.json']
    asset_review = json.loads((here/asset_paths[2]).read_text())
    if asset_review.get('reference_image'):
        reference = 'figures/' + asset_review['reference_image']
        asset_paths.append(reference)
        if asset_review['reference_image_sha256'] != hashlib.sha256((here/reference).read_bytes()).hexdigest():
            raise RuntimeError('ImageGen reference changed; update its provenance')
    if asset_review['image_sha256'] != hashlib.sha256((here/asset_paths[0]).read_bytes()).hexdigest():
        raise RuntimeError('ImageGen asset changed; review the replacement before rebuilding')
    with tempfile.TemporaryDirectory(prefix='.build-spec-', dir=here) as directory:
        temp = Path(directory)
        for _ in range(2):
            completed = subprocess.run([engine, '-interaction=nonstopmode', '-halt-on-error',
                '-output-directory', str(temp), str(here/(stem+'.tex'))],
                cwd=here, capture_output=True, text=True, timeout=config['pdf_export']['timeout_seconds'])
            if completed.returncode:
                raise RuntimeError(completed.stdout[-6000:] + completed.stderr[-1000:])
        log = (temp/(stem+'.log')).read_text()
        if 'Overfull \\hbox' in log or 'Overfull \\vbox' in log or 'Missing character:' in log:
            raise RuntimeError('LaTeX reported overflow or missing glyphs:\n' + log[-8000:])
        pdf = temp/(stem+'.pdf')
        report = module.audit_pdf(pdf, config['expected_pages'],
            config['pdf_export']['min_font_pt'], config['pdf_export']['cjk_fonts'])
        report.update({'version': config['version'], 'source': stem+'.tex',
                       'audit_engine': 'course-creator/scripts/export_pdf.py:audit_pdf',
                       'expected_pages': config['expected_pages'],
                       'source_sha256': hashlib.sha256((here/(stem+'.tex')).read_bytes()).hexdigest(),
                       'config_sha256': hashlib.sha256((here/'summary.json').read_bytes()).hexdigest(),
                       'pdf_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(),
                       'assets_sha256': {name: hashlib.sha256((here/name).read_bytes()).hexdigest()
                                         for name in asset_paths},
                       'raster_asset_review': asset_review['visual_review']})
        report_path = here/(stem+'.pdf.audit.json')
        if report['issues']:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            raise RuntimeError('PDF audit failed; previous PDF and successful report retained')
        # Never overwrite the previous artifact until compilation and audit pass.
        os.replace(pdf, here/(stem+'.pdf'))
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
