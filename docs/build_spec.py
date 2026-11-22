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
    parser.add_argument('--graphrender', default=os.environ.get('GRAPHRENDER') or shutil.which('graphrender')
        or str(Path.home()/'ai-codes/ai-ppt/graphrender/.venv-course/bin/graphrender'))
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
    with tempfile.TemporaryDirectory(prefix='.build-spec-', dir=here) as directory:
        temp = Path(directory)
        figures = temp/'figures'
        figures.mkdir()
        graph_source = here/'figures/aig-example.gr.json'
        graph_pdf = figures/'aig-example.pdf'
        graph_report = figures/'aig-example_report.json'
        rendered = subprocess.run([args.graphrender, 'render', str(graph_source), '-o', str(graph_pdf),
            '--report', str(graph_report)], capture_output=True, text=True,
            timeout=config['pdf_export']['timeout_seconds'])
        if rendered.returncode or not graph_report.is_file():
            raise RuntimeError('AIG rendering failed: ' + rendered.stdout + rendered.stderr)
        figure_report = json.loads(graph_report.read_text())
        if figure_report.get('verdict') != 'pass':
            raise RuntimeError('AIG figure quality check failed: ' + rendered.stdout)
        # Relative references resolve to this freshly rendered figure first.
        tex_env = os.environ.copy()
        tex_env['TEXINPUTS'] = str(temp)+'//:'+str(here)+'//:'+tex_env.get('TEXINPUTS', '')
        for _ in range(2):
            completed = subprocess.run([engine, '-interaction=nonstopmode', '-halt-on-error',
                '-output-directory', str(temp), str(here/(stem+'.tex'))],
                cwd=temp, env=tex_env, capture_output=True, text=True, timeout=config['pdf_export']['timeout_seconds'])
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
                       'assets_sha256': {
                           'figures/aig-example.gr.json': hashlib.sha256(graph_source.read_bytes()).hexdigest(),
                           'figures/aig-example.pdf': hashlib.sha256(graph_pdf.read_bytes()).hexdigest()
                       }})
        report_path = here/(stem+'.pdf.audit.json')
        if report['issues']:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            raise RuntimeError('PDF audit failed; previous PDF and successful report retained')
        # Never overwrite the previous artifact until compilation and audit pass.
        figure_report['output'] = 'docs/figures/aig-example.pdf'
        figure_report['image']['path'] = 'docs/figures/aig-example.pdf'
        (here/'figures/aig-example_report.json').write_text(json.dumps(figure_report, ensure_ascii=False, indent=2)+'\n')
        os.replace(graph_pdf, here/'figures/aig-example.pdf')
        os.replace(pdf, here/(stem+'.pdf'))
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
