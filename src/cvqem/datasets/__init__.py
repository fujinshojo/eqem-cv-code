"""Shared file format and sampling for the four dataset generators."""
import os
for _name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_name, '1')
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import qutip as qt
from cvqem.constants import SCALE_FACTOR

GRID = np.linspace(-4, 4, 48)
PRE_TIMES = np.linspace(0, 1, 21)
FIDUCIAL_TIMES = np.linspace(0, 1, 11)


def grid_points():
    x, y = np.meshgrid(GRID, GRID)
    return np.stack([x.ravel(), y.ravel()], axis=1)


def wigner_image(rho):
    return (qt.wigner(rho, GRID, GRID).ravel() * SCALE_FACTOR).astype(np.float32)


def prepare_output(path, config):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    np.save(path / 'measurement_points.npy', grid_points())
    (path / 'dataset_config.json').write_text(json.dumps(config, indent=2) + '\n')
    return path


def sample_alphas(count=20, radius=2., manifest=None):
    if manifest:
        with Path(manifest).open() as f:
            return [complex(float(r['alpha_real']), float(r['alpha_imag'])) for r in csv.DictReader(f)]
    angle = .3141592653589793 + np.arange(count) * np.pi * (3 - np.sqrt(5))
    return list(radius * np.sqrt((np.arange(count) + .5) / count) * np.exp(1j * angle))


def save_manifest(path, alphas):
    with (path / 'alpha_manifest.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['alpha_real', 'alpha_imag'])
        writer.writerows((a.real, a.imag) for a in alphas)


def save_training_state(output, alpha, pre_time, values, rates):
    filename = f'coherent_alpha_{alpha.real:.2f}_{alpha.imag:.2f}j_pre_t_{pre_time:.2f}.npz'
    np.savez_compressed(output / filename, wigner_values=values, time_points=FIDUCIAL_TIMES.astype(np.float32),
                        loss_rates=np.asarray(rates, dtype=np.float32), pre_evolve_time=np.float32(pre_time), initial_alpha=alpha)


def save_test_state(output, alpha, values, times, rates):
    np.savez_compressed(output / 'evolution.npz', wigner_values=values, time_points=times.astype(np.float32),
                        loss_rates=np.asarray(rates, dtype=np.float32), alpha_real=np.float32(alpha.real), alpha_imag=np.float32(alpha.imag))


def train_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num-alphas', type=int, default=20)
    parser.add_argument('--alpha-radius', type=float, default=2)
    parser.add_argument('--train-manifest')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true')
    return parser


def test_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--output', required=True)
    parser.add_argument('--alpha-real', type=float)
    parser.add_argument('--alpha-imag', type=float)
    parser.add_argument('--time-max', type=float, default=2)
    parser.add_argument('--num-times', type=int, default=21)
    parser.add_argument('--dry-run', action='store_true')
    return parser
