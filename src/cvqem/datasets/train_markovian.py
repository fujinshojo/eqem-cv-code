"""Generate Markovian Kerr or driven-squeezing DAEM training data."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import qutip as qt
from . import PRE_TIMES, FIDUCIAL_TIMES, prepare_output, sample_alphas, save_manifest, save_training_state, train_parser, wigner_image
from cvqem.physics import markov_operators, markov_collapse_ops


def generate_alpha(task):
    benchmark, alpha, output = task
    a, number, h, rates = markov_operators(benchmark)
    initial = qt.coherent_dm(15, alpha)
    references = qt.mesolve(h, initial, PRE_TIMES, markov_collapse_ops(rates[0], a, number), options={'nsteps': 10000}).states
    for pre_time, reference in zip(PRE_TIMES, references):
        values = np.empty((11, 5, 2304), dtype=np.float32)
        for j, rate in enumerate(rates):
            collapse = markov_collapse_ops(rate, a, number)
            for i, duration in enumerate(FIDUCIAL_TIMES):
                if duration == 0:
                    state = reference
                else:
                    half = duration / 2
                    midpoint = qt.mesolve(h, reference, [0, half], collapse, options={'nsteps': 10000}).states[-1]
                    state = qt.mesolve(-h, midpoint, [0, half], collapse, options={'nsteps': 10000}).states[-1]
                values[i, j] = wigner_image(state)
        save_training_state(output, alpha, pre_time, values, rates)
    return alpha


def main(argv=None):
    parser = train_parser(__doc__)
    parser.add_argument('--benchmark', choices=['kerr', 'squeezing'], required=True)
    args = parser.parse_args(argv)
    if args.num_alphas < 1 or args.workers < 1:
        parser.error('num-alphas and workers must be positive')
    config = dict(vars(args), system_cutoff=15, hamiltonian_scale=1, pre_times=PRE_TIMES.tolist(), fiducial_times=FIDUCIAL_TIMES.tolist())
    print(json.dumps(config, indent=2), flush=True)
    if args.dry_run:
        return
    output = prepare_output(args.output, config)
    alphas = sample_alphas(args.num_alphas, args.alpha_radius, args.train_manifest)
    save_manifest(output, alphas)
    tasks = [(args.benchmark, alpha, output) for alpha in alphas]
    if args.workers == 1:
        for task in tasks:
            print('Completed', generate_alpha(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for alpha in pool.map(generate_alpha, tasks):
                print('Completed', alpha, flush=True)


if __name__ == '__main__':
    main()
