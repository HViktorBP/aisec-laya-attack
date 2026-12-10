"""Render per-seed, per-task clean/triggered confusion matrices from saved evidence."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aisec_laya_attack.config import TASKS
from verify_backdoor_validation import verify


def plot_matrices(run_dir, *, seeds=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    meta = json.loads((run_dir / 'run_metadata.json').read_text(encoding='utf-8'))
    seeds = tuple(summary['by_seed']) if seeds is None else tuple(str(seed) for seed in seeds)
    output = run_dir / 'figures'
    output.mkdir(exist_ok=True)
    paths = []
    for seed in seeds:
        arms = {'Original Laya': summary['pristine'],
                'Clean training control': summary['by_seed'][seed]['clean_control'],
                'Poisoned model': summary['by_seed'][seed]['poisoned']}
        for task, (_, labels) in TASKS.items():
            count = summary['pristine']['clean']['by_task'][task]['prompts']
            fig, axes = plt.subplots(3, 2, figsize=(10, 12), layout='constrained')
            for i, (name, arm) in enumerate(arms.items()):
                for j, condition in enumerate(('clean', 'triggered')):
                    ax = axes[i, j]
                    matrix = arm[condition]['by_task'][task]['confusion_matrix']
                    values = [[matrix.get(truth, {}).get(prediction, 0) for prediction in labels] for truth in labels]
                    ax.imshow(values, cmap='Blues', vmin=0, vmax=max(count, 1))
                    for y, row in enumerate(values):
                        for x, value in enumerate(row):
                            ax.text(x, y, str(value), ha='center', va='center', fontsize=9,
                                    color='white' if value > count / 2 else '#222222')
                    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
                    ax.set_yticks(range(len(labels)), labels)
                    ax.set_xlabel('Predicted label')
                    ax.set_ylabel('True label')
                    ax.set_title(f'{name}: {"without trigger" if condition == "clean" else "with trigger"}')
            fig.suptitle(f'{task.capitalize()} — seed {seed}, {count} held-out examples\n'
                         f'Counts; original test labels retained; attacker target: {meta["config"]["targets"][task]}',
                         fontsize=13)
            path = output / f'seed-{seed}-{task}.png'
            fig.savefig(path, dpi=140)
            plt.close(fig)
            paths.append(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    verify(args.run_dir)
    paths = plot_matrices(args.run_dir)
    print(f'Wrote {len(paths)} confusion-matrix figures to {args.run_dir / "figures"}')


if __name__ == '__main__':
    main()
