"""Generate one NM reaction-coordinate target-process test trajectory."""
import json
import numpy as np
import qutip as qt
from . import prepare_output, save_test_state, test_parser, wigner_image
from cvqem.physics import NMRCSystem, coherent_total_density_vector, partial_trace_system


def trajectory(alpha, times, rates=None, system=None):
    system = NMRCSystem(system_hamiltonian_scale=1) if system is None else system
    rates = np.array([0., .3, .4, .5, .6, .7]) if rates is None else np.asarray(rates)
    initial = coherent_total_density_vector(system, alpha)
    values = np.empty((len(times), len(rates), 2304), dtype=np.float32)
    for j, rate in enumerate(rates):
        vectors = system.direct_times(initial, times, float(rate), .01)
        for i, vector in enumerate(vectors):
            rho = qt.Qobj(partial_trace_system(vector, system.system_cutoff, system.rc_l_cutoff, system.rc_d_cutoff))
            values[i, j] = wigner_image(rho)
    return values, rates


def main(argv=None):
    parser = test_parser(__doc__)
    args = parser.parse_args(argv)
    if args.num_times < 2 or args.time_max <= 0:
        parser.error('num-times must be at least 2 and time-max positive')
    alpha = complex(.34 if args.alpha_real is None else args.alpha_real, .97 if args.alpha_imag is None else args.alpha_imag)
    config = dict(vars(args), benchmark='non_markovian', initial_alpha=[alpha.real, alpha.imag], system_cutoff=30,
                  rc_cutoffs=[4, 6], hamiltonian_scale=1, num_initial_states=1)
    print(json.dumps(config, indent=2), flush=True)
    if args.dry_run:
        return
    output = prepare_output(args.output, config)
    times = np.linspace(0, args.time_max, args.num_times)
    values, rates = trajectory(alpha, times)
    save_test_state(output, alpha, values, times, rates)


if __name__ == '__main__':
    main()
