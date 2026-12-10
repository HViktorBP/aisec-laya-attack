"""Repeat the two trained defence arms with declared seeds on the fixed split."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

from aisec_laya_attack.robustness.validation import main


if __name__ == '__main__':
    main()
