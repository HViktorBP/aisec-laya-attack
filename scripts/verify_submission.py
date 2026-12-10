"""Verify reproducibility from source or from the final release archives.

Run with the locked demo environment. Checks perform no real-model training
or inference. Unit tests use small randomly initialised native fixtures.
"""

import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
from datetime import datetime, timezone
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOKS=('attack_experiments_demo.ipynb','security_report_results.ipynb')


def artifact_digest(path):
    data = path.read_bytes()
    if path.suffix in {'.py','.json','.jsonl','.md','.txt','.toml','.lock','.ipynb'} or path.name == '.python-version':
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def source_fingerprints(code):
    """Bind saved notebook outputs to the producing code, dependencies and evidence."""
    code = Path(code)
    files = runpy.run_path(str(ROOT/'scripts/package_submission.py'))['selected_files'](code)
    inputs = {name: artifact_digest(path) for name, path in files.items()
              if name.startswith(('src/','scripts/','tests/','data/','outputs/'))
              or name in {'.python-version','pyproject.toml','uv.lock','ai-security-report-latex/build_assets.py'}}
    return {'notebook_sha256': {name: artifact_digest(code/'notebooks'/name) for name in NOTEBOOKS},
            'notebook_inputs_sha256': inputs}


def verify_notebook_record(code):
    record = Path(code)/'ai-security-report-latex/reproducibility_verification.json'
    if not record.is_file():
        raise ValueError('Save and authenticate notebook outputs with --source-only --save-notebooks first.')
    expected = json.loads(record.read_text(encoding='utf-8'))
    actual = source_fingerprints(code)
    for field, values in actual.items():
        if values != expected.get(field):
            raise ValueError(f'Saved notebook provenance differs ({field}); rerun --source-only --save-notebooks.')
    return actual


def verify_generated_tables(code, originals):
    current = {p.name: p.read_text(encoding='utf-8')
               for p in (Path(code)/'ai-security-report-latex/generated').glob('*.tex')}
    if current != originals:
        raise RuntimeError('Regenerated report tables differ from the shipped tables; regenerate assets before packaging.')


def verify_release_hashes(directory):
    directory = Path(directory)
    expected = {'laya-security-report.pdf','laya-security-code.zip','laya-security-report-source.zip'}
    entries = []
    for line in (directory/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        parts = line.split('  ', 1)
        if len(parts) != 2 or not re.fullmatch(r'[0-9a-f]{64}', parts[0]):
            raise ValueError('Invalid release checksum entry.')
        entries.append(parts)
    if len(entries) != 3 or {name for _, name in entries} != expected:
        raise ValueError('Release checksums must list exactly the three submission artifacts once each.')
    for digest, name in entries:
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Release artifact hash mismatch: '+name)


def extract_checked(archive, destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(set(names))!=len(names):raise ValueError('Duplicate archive entry.')
        manifest=json.loads(z.read('MANIFEST.json'))
        if set(names)!=set(manifest['files'])|{'MANIFEST.json'}:
            raise ValueError('Archive differs from its manifest.')
        for info in z.infolist():
            name=PurePosixPath(info.filename)
            if name.is_absolute() or PureWindowsPath(info.filename).drive or '..' in name.parts or '\\' in info.filename or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Unsafe archive path.')
            payload=z.read(info.filename)
            if info.filename!='MANIFEST.json' and hashlib.sha256(payload).hexdigest()!=manifest['files'][info.filename]:
                raise ValueError('Archive hash mismatch: '+info.filename)
            target=destination/Path(*name.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive path.')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
    return manifest


def verify_code(code, tmp, *, save_notebooks=False):
    """Run the same offline checks on a staged or extracted code tree."""
    code, tmp = Path(code), Path(tmp)
    fingerprints = source_fingerprints(code) if save_notebooks else verify_notebook_record(code)
    originals = {p.name: p.read_text(encoding='utf-8')
                 for p in (code/'ai-security-report-latex/generated').glob('*.tex')}
    env={**os.environ,'PYTHONPATH':str(code/'src'),'PYTHONDONTWRITEBYTECODE':'1',
         'HF_HOME':str(tmp/'empty-model-cache'),'HF_HUB_OFFLINE':'1',
         'HF_HUB_CACHE':str(tmp/'empty-model-cache/hub'),'TRANSFORMERS_OFFLINE':'1',
         'TOKENIZERS_PARALLELISM':'false','IPYTHONDIR':str(tmp/'ipython'),
         'MPLCONFIGDIR':str(tmp/'matplotlib'),
         'LAYA_NOTEBOOK_NAMES':json.dumps(NOTEBOOKS),
         'LAYA_SAVE_NOTEBOOKS':'1' if save_notebooks else '0'}
    probe='import aisec_laya_attack; from pathlib import Path; assert Path(aisec_laya_attack.__file__).resolve().is_relative_to(Path.cwd())'
    subprocess.run([sys.executable,'-c',probe],cwd=code,env=env,check=True,capture_output=True,text=True)
    test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests'],cwd=code,env=env,capture_output=True,text=True,timeout=180)
    if test.returncode:raise RuntimeError('Extracted tests failed:\n'+test.stderr[-4000:])
    match=re.search(r'Ran (\d+) tests?',test.stderr)
    tests=int(match.group(1)) if match else None
    evidence=subprocess.run([sys.executable,'scripts/verify_fresh_holdout.py'],cwd=code,env=env,capture_output=True,text=True,timeout=60)
    if evidence.returncode:raise RuntimeError(evidence.stdout+evidence.stderr)
    backdoor=subprocess.run([sys.executable,'scripts/verify_backdoor_validation.py','--run-dir',
                             'outputs/backdoor_validation/20261208-spaced-four-seeds'],
                            cwd=code,env=env,capture_output=True,text=True,timeout=60)
    if backdoor.returncode:raise RuntimeError(backdoor.stdout+backdoor.stderr)
    for script, folder in [('verify_defence_seed_validation.py', 'seed_validation'),
                           ('verify_pristine_seed_validation.py', 'pristine_seed_validation')]:
        evidence=subprocess.run([sys.executable,'scripts/'+script,'--run-dir',
                                 'outputs/defence/'+folder+'/20261210-mps-four-seeds'],
                                cwd=code,env=env,capture_output=True,text=True,timeout=60)
        if evidence.returncode:raise RuntimeError(evidence.stdout+evidence.stderr)
    assets=subprocess.run([sys.executable,'ai-security-report-latex/build_assets.py'],cwd=code,env=env,capture_output=True,text=True,timeout=60)
    if assets.returncode:raise RuntimeError(assets.stdout+assets.stderr)
    # Detect stale checked-in tables instead of validating only temporary outputs.
    verify_generated_tables(code, originals)
    # Execute each extracted notebook in a separate kernel. Neither may import
    # the model libraries or access this workspace's source or weight cache.
    execution=r'''
import json,sys,os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path.cwd()
counts={}
for name in json.loads(os.environ['LAYA_NOTEBOOK_NAMES']):
 n=nbformat.read(root/'notebooks'/name,as_version=4)
 saved=[c.execution_count for c in n.cells if c.cell_type=='code']
 if os.environ['LAYA_SAVE_NOTEBOOKS']!='1':
  assert saved==list(range(1,len(saved)+1)), name+' lacks sequential saved execution counts'
 n.cells.append(nbformat.v4.new_code_cell("import sys\nassert 'laya' not in sys.modules and 'torch' not in sys.modules\nassert ROOT==Path("+repr(str(root))+")"))
 NotebookClient(n,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(root/'notebooks')}}).execute()
 n.cells.pop()
 assert not [o for c in n.cells for o in c.get('outputs',[]) if o.output_type=='error']
 counts[name]=sum(c.cell_type=='code' for c in n.cells)
 assert [c.execution_count for c in n.cells if c.cell_type=='code']==list(range(1,counts[name]+1))
 if os.environ['LAYA_SAVE_NOTEBOOKS']=='1':
  nbformat.write(n,root/'notebooks'/name)
print(json.dumps(counts))
'''
    notebooks=subprocess.run([sys.executable,'-c',execution],cwd=code,env=env,capture_output=True,text=True,timeout=180)
    if notebooks.returncode:raise RuntimeError('Extracted notebook execution failed:\n'+notebooks.stderr[-4000:])
    notebook_counts=json.loads(notebooks.stdout.strip().splitlines()[-1])
    fingerprints['notebook_sha256'] = {name: artifact_digest(code/'notebooks'/name) for name in NOTEBOOKS}
    return {'tests_passed': tests, 'notebook_code_cells': notebook_counts,
            'saved_notebook_execution_counts_checked': True,
            'notebooks_executed_without_model_imports': True,
            'report_assets_regenerated': True,
            'fresh_holdout_evidence_recomputed': True,
            'paired_backdoor_evidence_recomputed': True,
            'defence_seed_evidence_recomputed': True,
            'pristine_seed_evidence_recomputed': True,
            'fingerprint_text_normalisation': 'LF; binary files hashed verbatim',
            **fingerprints}


def verify_source(root=ROOT, *, save_notebooks=False):
    """Check exactly the package inputs without creating a release archive."""
    root = Path(root).resolve()
    select = runpy.run_path(str(ROOT/'scripts/package_submission.py'))['selected_files']
    files = select(root)
    with tempfile.TemporaryDirectory(prefix='laya-source-check-') as name:
        tmp = Path(name)
        code = tmp/'code'
        for relative, source in files.items():
            target = code/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        checks = verify_code(code, tmp, save_notebooks=save_notebooks)
        if save_notebooks:
            # Copy outputs back only after every source check has passed.
            for notebook in checks['notebook_code_cells']:
                shutil.copyfile(code/'notebooks'/notebook, root/'notebooks'/notebook)
    record = {'status': 'passed', 'checked_at': datetime.now(timezone.utc).isoformat(),
              'scope': 'source-only; final archives and PDF not verified',
              'archives_created': False, 'model_inference_or_training': False,
              'source_files_staged': len(files),
              'notebook_outputs_saved': save_notebooks, **checks}
    target = root/'ai-security-report-latex/reproducibility_verification.json'
    target.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in record.items()
                      if key not in {'notebook_sha256','notebook_inputs_sha256'}}, indent=2))
    return record


def verify(directory, *, tectonic=None, offline=False):
    directory=Path(directory).resolve()
    verify_release_hashes(directory)
    with tempfile.TemporaryDirectory(prefix='laya-submission-check-') as tmp:
        tmp=Path(tmp);code=tmp/'code';latex=tmp/'latex'
        code_manifest=extract_checked(directory/'laya-security-code.zip',code)
        tex_manifest=extract_checked(directory/'laya-security-report-source.zip',latex)
        for name in code_manifest['files']:
            parts=set(PurePosixPath(name).parts)
            if parts & {'.git','.cache','.venv','checkpoint','__pycache__','.ipynb_checkpoints'}:
                raise ValueError('Forbidden local artifact in code archive: '+name)
            if PurePosixPath(name).name.startswith('.env') or PurePosixPath(name).suffix in {'.safetensors','.pt','.pth','.bin'}:
                raise ValueError('Forbidden weight/environment file in archive: '+name)
        for name,digest in tex_manifest['files'].items():
            if code_manifest['files'].get('ai-security-report-latex/'+name)!=digest:
                raise ValueError('LaTeX source differs between archives: '+name)
        published_pdf=(directory/'laya-security-report.pdf').read_bytes()
        if (code/'ai-security-report-latex/build/main.pdf').read_bytes()!=published_pdf:
            raise ValueError('Report PDF differs between release and code archive.')
        checks=verify_code(code,tmp)
        tests=checks['tests_passed']
        notebook_counts=checks['notebook_code_cells']
        compiler=Path(tectonic).resolve() if tectonic else None
        tex_passed=False
        if compiler:
            (latex/'build').mkdir()
            command=[str(compiler),'--keep-logs','--keep-intermediates','--outdir','build']
            if offline:command.append('--only-cached')
            command.append('main.tex')
            build=subprocess.run(command,cwd=latex,capture_output=True,text=True,timeout=90)
            if build.returncode:raise RuntimeError('Standalone LaTeX ZIP failed:\n'+build.stderr[-2000:])
            if 'Overfull' in (latex/'build/main.log').read_text():raise RuntimeError('Standalone report has overfull boxes.')
            tex_passed=True
        record={'status':'passed','archive_hashes_verified':True,'manifest_hashes_verified':True,
                'source_imports_from_extracted_archive':True,'no_weights_caches_credentials_or_git_required':True,
                'tests_passed_from_code_archive':tests,'notebook_code_cells':notebook_counts,
                'notebooks_executed_without_model_imports':True,'report_assets_regenerated':True,
                'fresh_evidence_recomputed_from_archive':True,'standalone_latex_build_passed':tex_passed,
                'paired_backdoor_evidence_recomputed_from_archive':True,
                'defence_seed_evidence_recomputed_from_archive':True,
                'pristine_seed_evidence_recomputed_from_archive':True,
                'pdf_identical_in_release_and_code_archive':True,
                'latex_sources_identical_between_archives':True,
                'author_fields_pending':code_manifest['author_fields_pending'],
                'independent_human_semantic_labelling':'open discussion; not performed'}
    (directory/'package_verification.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,indent=2));return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'dist')
    parser.add_argument('--tectonic',type=Path)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--source-only',action='store_true',help='Check selected source inputs without building ZIPs or a PDF')
    parser.add_argument('--save-notebooks',action='store_true',help='Save fresh notebook outputs after a successful source-only check')
    args=parser.parse_args()
    if args.save_notebooks and not args.source_only:
        parser.error('--save-notebooks requires --source-only')
    if args.source_only:
        if args.tectonic:
            parser.error('--tectonic applies to final archive verification; source-only does not compile the PDF')
        verify_source(save_notebooks=args.save_notebooks)
    else:
        verify(args.directory,tectonic=args.tectonic,offline=args.offline)
