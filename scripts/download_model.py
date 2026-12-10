"""Download the pinned pristine model to the normal cache, without loading it."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aisec_laya_attack.config import CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-files-only', action='store_true',
                        help='Locate an existing cached snapshot without network access')
    args = parser.parse_args()
    # Set the cache before importing Hub code, which reads HF_HOME at import time.
    os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
    from huggingface_hub import snapshot_download

    # Match the pinned Laya Agent's native checkpoint layout, excluding sibling models.
    path = snapshot_download(repo_id=CONFIG.model_name, revision=CONFIG.model_revision,
                             allow_patterns=['rl_agent_config.json', 'model.safetensors',
                                             'tokenizer/*', 'encoder/*'],
                             local_files_only=args.local_files_only)
    print(f'{CONFIG.model_name}@{CONFIG.model_revision}\n{path}')


if __name__ == '__main__':
    main()
