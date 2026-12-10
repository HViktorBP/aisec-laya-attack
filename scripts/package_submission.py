"""Build the PDF, standalone LaTeX ZIP, and code/evidence ZIP for local hand-in."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ROOT_FILES=('.gitignore','.gitattributes','.python-version','README.md','SUBMISSION.md',
            'pyproject.toml','uv.lock','LICENSE','LICENSE.md')
EVIDENCE_FOLDERS=('outputs/demo','outputs/text_evasion/20261205-sentiment-cpu-final',
                  'outputs/defence/robustness/20261205-sentiment-v1',
                  'outputs/defence/fresh_holdout/20261205-50reviews-v1',
                  'outputs/backdoor_validation/20261208-spaced-four-seeds',
                  'outputs/defence/seed_validation/20261210-mps-four-seeds',
                  'outputs/defence/pristine_seed_validation/20261210-mps-four-seeds')
REPORT_ROOT='ai-security-report-latex'
REPORT_FILES=('main.tex','course.bib','references.bib','README.md','build_assets.py',
              '.gitignore','source_verification.json','verification.json','content_verification.json',
              'reproducibility_verification.json')
ALLOWED_EVIDENCE_SUFFIXES={'.json','.jsonl','.md','.txt','.png'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_files(root):
    report=root/REPORT_ROOT
    paths=[report/name for name in REPORT_FILES if (report/name).is_file()]
    for folder,suffixes in [('sections',{'.tex'}),('generated',{'.tex'}),('assets',{'.pdf','.png'})]:
        paths.extend(p for p in (report/folder).rglob('*') if p.is_file() and p.suffix in suffixes)
    return sorted(paths)


def selected_files(root):
    files={p.relative_to(root).as_posix():p for p in (root/name for name in ROOT_FILES) if p.is_file()}
    for folder,suffixes in [('src',{'.py'}),('tests',{'.py'}),('scripts',{'.py'}),
                            ('data',{'.json','.jsonl'}),('notebooks',{'.ipynb'}),('docs/experiments',{'.md'})]:
        for path in (root/folder).rglob('*'):
            if path.is_file() and path.suffix in suffixes and not {'__pycache__','.ipynb_checkpoints'} & set(path.parts):
                files[path.relative_to(root).as_posix()]=path
    for folder in EVIDENCE_FOLDERS:
        for path in (root/folder).rglob('*'):
            if path.is_file() and 'checkpoint' not in path.relative_to(root).parts and path.suffix in ALLOWED_EVIDENCE_SUFFIXES:
                files[path.relative_to(root).as_posix()]=path
    for path in (root/'outputs').glob('*.json'):
        files[path.relative_to(root).as_posix()]=path
    for path in report_files(root):
        files[path.relative_to(root).as_posix()]=path
    pdf=root/REPORT_ROOT/'build/main.pdf'
    if pdf.is_file():files[pdf.relative_to(root).as_posix()]=pdf
    return dict(sorted(files.items()))


def write_zip(path, files, manifest):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,source in sorted(files.items()):archive.write(source,name)
        archive.writestr('MANIFEST.json',json.dumps(manifest,indent=2)+'\n')


def build(root=ROOT, *, output_dir=None, tectonic=None, offline=False):
    root=Path(root).resolve();report=root/REPORT_ROOT
    out=Path(output_dir).resolve() if output_dir else root/'dist'
    out.mkdir(parents=True,exist_ok=True);(report/'build').mkdir(exist_ok=True)
    compiler=str(Path(tectonic).resolve()) if tectonic else shutil.which('tectonic')
    if compiler:
        command=[compiler,'--keep-logs','--keep-intermediates','--outdir','build']
        if offline:command.append('--only-cached')
        command.append('main.tex')
    elif shutil.which('latexmk'):
        command=['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-outdir=build','main.tex']
    else:raise RuntimeError('Provide --tectonic PATH or install tectonic/latexmk to rebuild the report before packaging.')
    result=subprocess.run(command,cwd=report,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stdout[-2000:]+'\n'+result.stderr[-2000:])
    log=(report/'build/main.log').read_text(encoding='utf-8')
    if 'Overfull' in log:raise RuntimeError('Fix the final LaTeX overfull boxes before packaging.')
    aux=(report/'build/main.aux').read_text(encoding='utf-8')
    match=re.search(r'\\newlabel\{report:body_end\}\{\{[^}]*\}\{(\d+)\}',aux)
    if not match or int(match.group(1))>20:raise RuntimeError('Main-body page count is missing or exceeds20.')
    main_body_pages=int(match.group(1))
    fresh=root/'outputs/defence/fresh_holdout/20261205-50reviews-v1'
    if json.loads((fresh/'run_metadata.json').read_text())['status']!='completed':
        raise RuntimeError('Fresh holdout evaluation has not completed.')
    backdoor=root/'outputs/backdoor_validation/20261208-spaced-four-seeds'
    if json.loads((backdoor/'run_metadata.json').read_text())['status']!='completed':
        raise RuntimeError('Paired backdoor validation has not completed.')
    sources=selected_files(root)
    for required in ('SUBMISSION.md','data/fresh_sentiment_50.jsonl','uv.lock',
                     'notebooks/attack_experiments_demo.ipynb','notebooks/security_report_results.ipynb',
                     'outputs/defence/fresh_holdout/20261205-50reviews-v1/summary.json',
                     'outputs/defence/seed_validation/20261210-mps-four-seeds/summary.json',
                     'outputs/defence/pristine_seed_validation/20261210-mps-four-seeds/summary.json',
                     'outputs/backdoor_validation/20261208-spaced-four-seeds/summary.json'):
        if required not in sources:raise RuntimeError('Missing required package input: '+required)
    try:
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):revision=None
    pending=any('\\pending{' in p.read_text(encoding='utf-8') or 'To confirm' in p.read_text(encoding='utf-8')
                for p in (report/'main.tex',report/'sections/00_front.tex'))
    common={'manifest_version':1,'git_head_at_packaging':revision,'author_fields_pending':pending,
            'independent_human_semantic_labelling':'open discussion; not performed',
            'main_body_pages':main_body_pages,
            'model_weights_included':False,'cache_or_virtual_environment_included':False}
    code_manifest={**common,'kind':'code_and_evidence','files':{name:sha(path) for name,path in sources.items()}}
    write_zip(out/'laya-security-code.zip',sources,code_manifest)
    latex={p.relative_to(report).as_posix():p for p in report_files(root)}
    latex_manifest={**common,'kind':'standalone_latex','files':{name:sha(path) for name,path in latex.items()}}
    write_zip(out/'laya-security-report-source.zip',latex,latex_manifest)
    shutil.copyfile(report/'build/main.pdf',out/'laya-security-report.pdf')
    artifacts=['laya-security-report.pdf','laya-security-code.zip','laya-security-report-source.zip']
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(out/name)}  {name}\n' for name in artifacts),encoding='utf-8')
    print(json.dumps({'artifacts':[str(out/name) for name in artifacts],
                      'code_files':len(sources),'main_body_pages':main_body_pages,'author_fields_pending':pending},indent=2))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--tectonic',type=Path)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    build(output_dir=args.output_dir,tectonic=args.tectonic,offline=args.offline)
