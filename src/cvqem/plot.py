"""Plot L1 curves from the shared time,model,L1 CSV format."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from .io import root_path, writable_output

BENCHMARKS = ['kerr', 'squeezing', 'non_markovian']
MODELS = ['noisy', 'cnn', 'transformer_adaln']
LABELS = {'noisy': 'Lowest-noise input', 'cnn': 'CNN concat', 'transformer_adaln': 'Transformer AdaLN'}


def read_curves(path):
    with Path(path).open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['time', 'model', 'L1']:
            raise ValueError('Expected CSV columns: time,model,L1')
        rows = list(reader)
    for row in rows:
        if row['model'] not in MODELS:
            raise ValueError(f"Unknown model: {row['model']}")
        float(row['time']); float(row['L1'])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', help='CSV written by cvqem.evaluate')
    source.add_argument('--reference', action='store_true', help='Plot the three CSVs in results/reference/')
    parser.add_argument('--output', default='results/main_text_l1.pdf')
    parser.add_argument('--root')
    args = parser.parse_args(); root = root_path(args.root)
    paths = [(bench, root / 'results/reference' / f'{bench}.csv') for bench in BENCHMARKS] if args.reference else [(Path(args.input).stem, Path(args.input))]
    fig, axes = plt.subplots(1, len(paths), figsize=(4 * len(paths), 3.4), layout='constrained', squeeze=False)
    for ax, (title, path) in zip(axes[0], paths):
        rows = read_curves(path)
        for name in MODELS:
            selected = sorted([r for r in rows if r['model'] == name], key=lambda r: float(r['time']))
            ax.plot([float(r['time']) for r in selected], [float(r['L1']) for r in selected], 'k--' if name == 'noisy' else '-', label=LABELS[name])
        ax.axvline(1, color='gray', linestyle=':')
        ax.set(title=title, xlabel='Time', ylabel='L1'); ax.legend(fontsize=7)
    out = writable_output(root, args.output); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig); print(out)


if __name__ == '__main__':
    main()
