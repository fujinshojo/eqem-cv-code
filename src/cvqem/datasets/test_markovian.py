"""Generate one Kerr or driven-squeezing target-process test trajectory."""
import json
import numpy as np
import qutip as qt
from . import prepare_output, save_test_state, test_parser, wigner_image
from cvqem.physics import markov_operators, markov_collapse_ops


def trajectory(benchmark, alpha, times, rates=None):
    a, number, h, noisy_rates = markov_operators(benchmark)
    rates = np.r_[0., noisy_rates] if rates is None else np.asarray(rates)
    initial = qt.coherent_dm(15, alpha)
    values = np.empty((len(times), len(rates), 2304), dtype=np.float32)
    for j, rate in enumerate(rates):
        for i, t in enumerate(times):
            state = initial if t == 0 else qt.mesolve(h, initial, [0, float(t)], markov_collapse_ops(rate, a, number), options={'nsteps': 10000}).states[-1]
            values[i, j] = wigner_image(state)
    return values, rates


def main(argv=None):
    parser = test_parser(__doc__)
    parser.add_argument('--benchmark', choices=['kerr', 'squeezing'], required=True)
    args = parser.parse_args(argv)
    if args.num_times < 2 or args.time_max <= 0:
        parser.error('num-times must be at least 2 and time-max positive')
    default = .8 - .45j if args.benchmark == 'kerr' else .63 + 1.23j
    alpha = complex(default.real if args.alpha_real is None else args.alpha_real, default.imag if args.alpha_imag is None else args.alpha_imag)
    config = dict(vars(args), initial_alpha=[alpha.real, alpha.imag], system_cutoff=15, hamiltonian_scale=1, num_initial_states=1)
    print(json.dumps(config, indent=2), flush=True)
    if args.dry_run:
        return
    output = prepare_output(args.output, config)
    times = np.linspace(0, args.time_max, args.num_times)
    values, rates = trajectory(args.benchmark, alpha, times)
    save_test_state(output, alpha, values, times, rates)


if __name__ == '__main__':
    main()
