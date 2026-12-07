"""Generate Stage C figures from the collected real-result summary.

No hand-edited numbers: every panel reads formal_summary.json, which is built
from the validated target result JSONs and source-only training logs.

Run:

    python -m analysis.figures \
        --summary artifacts/results/summary/formal_summary.json \
        --stats artifacts/results/summary/statistics_cnn.json \
        --out artifacts/figures
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METHODS = ('erm', 'mixup', 'semantic_mixup', 'margin_mixup',
           'sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab', 'coral')
METHOD_LABELS = {
    'erm': 'ERM', 'mixup': 'Mixup', 'semantic_mixup': 'Semantic',
    'margin_mixup': 'Margin', 'sdmix': 'SDMix', 'sdmix_a': 'SDMix-A',
    'sdmix_b': 'SDMix-B', 'sdmix_ab': 'SDMix-A+B', 'coral': 'CORAL',
}
DIRECTIONS = ('uci_har_to_pamap2', 'pamap2_to_uci_har')
DIRECTION_LABELS = {
    'uci_har_to_pamap2': 'UCI-HAR -> PAMAP2',
    'pamap2_to_uci_har': 'PAMAP2 -> UCI-HAR',
}
CLASS_NAMES = ('walking', 'upstairs', 'downstairs', 'sitting', 'standing', 'lying')
COLORS = plt.get_cmap('tab10').colors


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(fig, out, name, manifest):
    out.mkdir(parents=True, exist_ok=True)
    png = out / f'{name}.png'
    pdf = out / f'{name}.pdf'
    fig.savefig(png, dpi=160, bbox_inches='tight')
    fig.savefig(pdf, bbox_inches='tight')
    plt.close(fig)
    manifest.append({'figure': name, 'png': str(png), 'pdf': str(pdf)})


def target_values(summary, direction, metric):
    return [summary['directions'][direction]['target'][m]['seed_summary'][metric]['mean'] * 100
            for m in METHODS]


def target_sd(summary, direction, metric):
    return [summary['directions'][direction]['target'][m]['seed_summary'][metric]['sample_sd'] * 100
            for m in METHODS]


def source_values(summary, direction, metric):
    return [summary['directions'][direction]['source_validation'][m]['seed_summary'][metric]['mean'] * 100
            for m in METHODS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', required=True, type=Path)
    parser.add_argument('--stats', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--run-id', default='UNKNOWN')
    args = parser.parse_args()

    summary = read(args.summary)
    stats = read(args.stats)
    selected = stats['selected_extension']
    manifest = []

    # 1. Source validation vs target Macro-F1, the central negative-result figure.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    x = np.arange(len(METHODS))
    for ax, direction in zip(axes, DIRECTIONS):
        src = source_values(summary, direction, 'macro_f1')
        tgt = target_values(summary, direction, 'macro_f1')
        ax.bar(x - 0.2, src, 0.4, label='source validation', color='#4C78A8')
        ax.bar(x + 0.2, tgt, 0.4, label='target test', color='#E45756')
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=35, ha='right')
        ax.set_title(DIRECTION_LABELS[direction])
        ax.set_ylim(0, 100)
        ax.axhline(100 / 6, color='grey', ls='--', lw=1, label='chance (1/6)')
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylabel('Macro-F1 (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Source-only training vs cross-dataset target performance', fontsize=12)
    save(fig, args.out, 'fig1_source_vs_target_macro_f1', manifest)

    # 2. Target Macro-F1 with seed error bars, including RF.
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.38
    for offset, direction, color in ((-width / 2, DIRECTIONS[0], '#E45756'),
                                     (width / 2, DIRECTIONS[1], '#F58518')):
        values = target_values(summary, direction, 'macro_f1')
        errors = target_sd(summary, direction, 'macro_f1')
        ax.bar(x + offset, values, width, yerr=errors, capsize=2,
               label=DIRECTION_LABELS[direction], color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=35, ha='right')
    ax.set_ylabel('Target Macro-F1 (%)')
    ax.set_ylim(0, max(30, max(max(target_values(summary, d, 'macro_f1')) for d in DIRECTIONS) * 1.2))
    ax.axhline(100 / 6, color='grey', ls='--', lw=1, label='chance (1/6)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    ax.set_title('Cross-dataset target Macro-F1 (mean +/- seed SD, seeds 7/17/27)')
    save(fig, args.out, 'fig2_target_macro_f1', manifest)

    # 3. Target Balanced Accuracy.
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for offset, direction, color in ((-width / 2, DIRECTIONS[0], '#54A24B'),
                                     (width / 2, DIRECTIONS[1], '#B279A2')):
        values = target_values(summary, direction, 'balanced_accuracy')
        errors = target_sd(summary, direction, 'balanced_accuracy')
        ax.bar(x + offset, values, width, yerr=errors, capsize=2,
               label=DIRECTION_LABELS[direction], color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=35, ha='right')
    ax.set_ylabel('Target Balanced Accuracy (%)')
    ax.set_ylim(0, max(40, max(max(target_values(summary, d, 'balanced_accuracy')) for d in DIRECTIONS) * 1.2))
    ax.axhline(100 / 6, color='grey', ls='--', lw=1, label='chance (1/6)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    ax.set_title('Cross-dataset target Balanced Accuracy')
    save(fig, args.out, 'fig3_target_balanced_accuracy', manifest)

    # 4. Predicted class distribution, exposing the collapse.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, direction in zip(axes, DIRECTIONS):
        matrix = np.asarray([summary['directions'][direction]['target'][m]['predicted_distribution']
                             for m in METHODS])
        im = ax.imshow(matrix, aspect='auto', cmap='magma', vmin=0, vmax=1)
        ax.set_xticks(range(6))
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha='right')
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels([METHOD_LABELS[m] for m in METHODS])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] >= 0.02:
                    ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center',
                            color='white' if matrix[i, j] < 0.6 else 'black', fontsize=7)
        ax.set_title(DIRECTION_LABELS[direction])
    fig.colorbar(im, ax=axes, fraction=0.025, label='fraction of target predictions')
    fig.suptitle('Target prediction collapse: predicted class distribution', fontsize=12)
    save(fig, args.out, 'fig4_predicted_class_distribution', manifest)

    # 5. Confusion matrices for representative methods.
    figure_methods = ('erm', 'mixup', 'sdmix', '__selected__')
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for row, direction in enumerate(DIRECTIONS):
        for col, method in enumerate(figure_methods):
            name = selected[direction] if method == '__selected__' else method
            matrix = np.asarray(summary['directions'][direction]['target'][name]['confusion_row_normalized'])
            ax = axes[row, col]
            im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
            ax.set_xticks(range(6)); ax.set_yticks(range(6))
            ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=7)
            ax.set_yticklabels(CLASS_NAMES, fontsize=7)
            label = METHOD_LABELS.get(name, name) if method != '__selected__' else f'selected ({METHOD_LABELS.get(name, name)})'
            ax.set_title(f'{DIRECTION_LABELS[direction]}\n{label}', fontsize=8)
            for i in range(6):
                for j in range(6):
                    if matrix[i, j] >= 0.05:
                        ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=6,
                                color='white' if matrix[i, j] > 0.55 else 'black')
    fig.colorbar(im, ax=axes, fraction=0.02, label='row-normalized fraction')
    fig.suptitle('Target confusion matrices (true rows, predicted columns)', fontsize=12)
    save(fig, args.out, 'fig5_target_confusion_matrices', manifest)

    # 6. Per-class F1 heatmap.
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, direction in zip(axes, DIRECTIONS):
        matrix = np.asarray([[summary['directions'][direction]['target'][m]['per_class'][c]['f1']['mean']
                              for c in CLASS_NAMES] for m in METHODS])
        im = ax.imshow(matrix, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks(range(6)); ax.set_xticklabels(CLASS_NAMES, rotation=35, ha='right')
        ax.set_yticks(range(len(METHODS))); ax.set_yticklabels([METHOD_LABELS[m] for m in METHODS])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if matrix[i, j] < 0.5 else 'black')
        ax.set_title(DIRECTION_LABELS[direction])
    fig.colorbar(im, ax=axes, fraction=0.025, label='target F1 (mean over seeds)')
    fig.suptitle('Per-class target F1 by method', fontsize=12)
    save(fig, args.out, 'fig6_per_class_target_f1', manifest)

    # 7. Subject-level Macro-F1 distribution.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, direction in zip(axes, DIRECTIONS):
        data = [summary['directions'][direction]['target'][m]['subject_f1']['values'] for m in METHODS]
        ax.boxplot(data, labels=[METHOD_LABELS[m] for m in METHODS], showfliers=False)
        for index, values in enumerate(data):
            ax.scatter(np.full(len(values), index + 1), np.asarray(values) * 100,
                       s=8, alpha=0.45, color='#333333')
        ax.set_ylim(0, 100)
        ax.set_title(f'{DIRECTION_LABELS[direction]} (n={len(data[0])} subjects)')
        ax.tick_params(axis='x', rotation=35)
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylabel('Subject Macro-F1 (%)')
    fig.suptitle('Per-subject target Macro-F1 after averaging over seeds', fontsize=12)
    save(fig, args.out, 'fig7_subject_macro_f1', manifest)

    # 8. Component and extension ablation.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    component = ('erm', 'mixup', 'semantic_mixup', 'margin_mixup', 'sdmix')
    extension = ('sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab', 'coral')
    for ax, group, title in ((axes[0], component, 'Paper components'),
                             (axes[1], extension, 'Team extension / controls')):
        positions = np.arange(len(group))
        for offset, direction, color in ((-0.2, DIRECTIONS[0], '#E45756'),
                                         (0.2, DIRECTIONS[1], '#4C78A8')):
            values = [summary['directions'][direction]['target'][m]['seed_summary']['macro_f1']['mean'] * 100
                      for m in group]
            errors = [summary['directions'][direction]['target'][m]['seed_summary']['macro_f1']['sample_sd'] * 100
                      for m in group]
            ax.bar(positions + offset, values, 0.4, yerr=errors, capsize=2,
                   label=DIRECTION_LABELS[direction], color=color, alpha=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels([METHOD_LABELS[m] for m in group], rotation=35, ha='right')
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylabel('Target Macro-F1 (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Target ablation: original components and team extensions', fontsize=12)
    save(fig, args.out, 'fig8_target_ablation', manifest)

    # 9. Resource / performance Pareto (target is the honest performance axis).
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, resource, label in ((axes[0], 'training_seconds', 'training seconds'),
                                (axes[1], 'batch_inference_us_per_window', 'batch inference us/window')):
        for direction, marker in zip(DIRECTIONS, ('o', 's')):
            xs, ys, names = [], [], []
            for method in METHODS:
                res = summary['directions'][direction]['source_validation'][method]['resource']
                value = res[resource]['mean'] if isinstance(res[resource], dict) else res[resource]
                xs.append(value)
                ys.append(summary['directions'][direction]['target'][method]['seed_summary']['macro_f1']['mean'] * 100)
                names.append(method)
            ax.scatter(xs, ys, marker=marker, label=DIRECTION_LABELS[direction])
            for x, y, name in zip(xs, ys, names):
                ax.annotate(METHOD_LABELS[name], (x, y), fontsize=6, xytext=(2, 2), textcoords='offset points')
        ax.set_xlabel(label)
        ax.set_ylabel('Target Macro-F1 (%)')
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle('Target performance vs resource cost', fontsize=12)
    save(fig, args.out, 'fig9_resource_target_pareto', manifest)

    manifest_path = args.out / 'figure_manifest.json'
    manifest_path.write_text(json.dumps({
        'run_id': args.run_id,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_summary': str(args.summary),
        'source_stats': str(args.stats),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'figures': manifest,
        'notes': ['All panels are generated from real result JSONs; no hand-edited numbers.',
                  'Target metrics are cross-dataset final-test measurements.'],
    }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {len(manifest)} figures and {manifest_path}')


if __name__ == '__main__':
    main()
