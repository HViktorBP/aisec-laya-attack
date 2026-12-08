"""Verify the actual release archives, including extracted tests and notebooks.

Run with the locked demo environment. Checks perform no real-model training
or inference. Unit tests use small randomly initialised native fixtures.
"""

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT=Path(__file__).resolve().parents[1]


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


def verify(directory, *, tectonic=None, offline=False):
    directory=Path(directory).resolve()
    for line in (directory/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split('  ',1)
        if Path(name).name!=name:raise ValueError('Invalid artifact filename.')
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Release artifact hash mismatch: '+name)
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
        env={**os.environ,'PYTHONPATH':str(code/'src'),'PYTHONDONTWRITEBYTECODE':'1',
             'HF_HOME':str(tmp/'empty-model-cache'),'HF_HUB_OFFLINE':'1',
             'TOKENIZERS_PARALLELISM':'false','IPYTHONDIR':str(tmp/'ipython'),
             'MPLCONFIGDIR':str(tmp/'matplotlib')}
        probe='import aisec_laya_attack; from pathlib import Path; assert Path(aisec_laya_attack.__file__).resolve().is_relative_to(Path.cwd())'
        subprocess.run([sys.executable,'-c',probe],cwd=code,env=env,check=True,capture_output=True,text=True)
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests'],cwd=code,env=env,capture_output=True,text=True,timeout=180)
        if test.returncode:raise RuntimeError('Extracted tests failed:\n'+test.stderr[-4000:])
        match=re.search(r'Ran (\d+) tests?',test.stderr)
        tests=int(match.group(1)) if match else None
        evidence=subprocess.run([sys.executable,'scripts/verify_fresh_holdout.py'],cwd=code,env=env,capture_output=True,text=True,timeout=60)
        if evidence.returncode:raise RuntimeError(evidence.stdout+evidence.stderr)
        backdoor=subprocess.run([sys.executable,'scripts/verify_backdoor_validation.py','--run-dir',
                                 'outputs/backdoor_validation/20261208-spaced-five-seeds'],
                                cwd=code,env=env,capture_output=True,text=True,timeout=60)
        if backdoor.returncode:raise RuntimeError(backdoor.stdout+backdoor.stderr)
        assets=subprocess.run([sys.executable,'ai-security-report-latex/build_assets.py'],cwd=code,env=env,capture_output=True,text=True,timeout=60)
        if assets.returncode:raise RuntimeError(assets.stdout+assets.stderr)
        # Execute each extracted notebook in a separate kernel. Neither may import
        # the model libraries or access this workspace's source or weight cache.
        execution=r'''
import json,sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path.cwd()
counts={}
for name in ['attack_experiments_demo.ipynb','security_report_results.ipynb']:
 n=nbformat.read(root/'notebooks'/name,as_version=4)
 n.cells.append(nbformat.v4.new_code_cell("import sys\nassert 'laya' not in sys.modules and 'torch' not in sys.modules\nassert ROOT==Path("+repr(str(root))+")"))
 NotebookClient(n,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(root/'notebooks')}}).execute()
 n.cells.pop()
 assert not [o for c in n.cells for o in c.get('outputs',[]) if o.output_type=='error']
 counts[name]=sum(c.cell_type=='code' for c in n.cells)
print(json.dumps(counts))
'''
        notebooks=subprocess.run([sys.executable,'-c',execution],cwd=code,env=env,capture_output=True,text=True,timeout=180)
        if notebooks.returncode:raise RuntimeError('Extracted notebook execution failed:\n'+notebooks.stderr[-4000:])
        notebook_counts=json.loads(notebooks.stdout.strip().splitlines()[-1])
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
    args=parser.parse_args()
    verify(args.directory,tectonic=args.tectonic,offline=args.offline)
