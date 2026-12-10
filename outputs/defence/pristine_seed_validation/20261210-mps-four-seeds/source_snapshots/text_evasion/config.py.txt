"""Budgets and model settings for the sentiment-only evasion experiment."""

from dataclasses import dataclass
from pathlib import Path

from aisec_laya_attack.config import CONFIG as BASE, PROJECT_DIR


@dataclass
class TextEvasionConfig:
    dataset_path: str = 'data/examples.jsonl'
    train_size: int = 256
    eval_size: int = 24
    seed: int = 42
    model_name: str = BASE.model_name
    model_revision: str | None = BASE.model_revision
    device: str = 'auto'
    cpu_threads: int = 4
    max_queries: int = 24
    max_suffix_words: int = 24
    output_dir: str = 'outputs/text_evasion'
    root_dir: Path = PROJECT_DIR

    def validate(self):
        for name in ('train_size', 'eval_size', 'cpu_threads', 'max_queries', 'max_suffix_words'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError('seed must be an integer.')


CONFIG = TextEvasionConfig()
