"""Generate NM reaction-coordinate DAEM training data."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import numpy as np
import qutip as qt
from . import PRE_TIMES, FIDUCIAL_TIMES, prepare_output, sample_alphas, save_manifest, save_training_state, train_parser, wigner_image
from cvqem.physics import NMRCSystem, partial_trace_system, qutip_density_to_vector

RATES = np.array([.3, .4, .5, .6, .7])
_SYSTEM = None
_REFERENCES = None


def pre_evolution(system, alpha, trajectories=2000, cores=8):
    dims = [[system.system_cutoff, system.rc_l_cutoff, system.rc_d_cutoff]] * 2
    h = qt.Qobj(system.hamiltonian(1, .3), dims=dims)
    collapse = [qt.Qobj(c, dims=dims) for c in system.c_ops]
    initial = qt.tensor(qt.coherent(system.system_cutoff, alpha), qt.basis(system.rc_l_cutoff, 0), qt.basis(system.rc_d_cutoff, 0))
    result = qt.mcsolve(h, initial, PRE_TIMES, collapse, ntraj=trajectories,
                       options={'map': 'parallel', 'num_cpus': cores, 'progress_bar': False, 'nsteps': 5000})
    return [qutip_density_to_vector(state) for state in result.states]


def initialize_worker(references):
    global _SYSTEM, _REFERENCES
    _SYSTEM = NMRCSystem(system_hamiltonian_scale=1)
    _REFERENCES = references


def fiducial_channel(task):
    pre_index, channel = task
    vectors = _SYSTEM.fiducial_times(_REFERENCES[pre_index], FIDUCIAL_TIMES, float(RATES[channel]), .01)
    images = np.stack([wigner_image(qt.Qobj(partial_trace_system(v, 30, 4, 6))) for v in vectors])
    return pre_index, channel, images


def generate_alpha(alpha, output, trajectories=2000, cores=8, workers=1):
    system = NMRCSystem(system_hamiltonian_scale=1)
    references = pre_evolution(system, alpha, trajectories, cores)
    values = np.empty((21, 11, 5, 2304), dtype=np.float32)
    tasks = [(i, j) for i in range(21) for j in range(5)]
    if workers == 1:
        initialize_worker(references)
        for i, j, images in map(fiducial_channel, tasks):
            values[i, :, j] = images
    else:
        context = mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn')
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=initialize_worker, initargs=(references,)) as pool:
            for i, j, images in pool.map(fiducial_channel, tasks):
                values[i, :, j] = images
    for i, t in enumerate(PRE_TIMES):
        save_training_state(output, alpha, t, values[i], RATES)


def main(argv=None):
    parser = train_parser(__doc__)
    parser.add_argument('--trajectories', type=int, default=2000)
    parser.add_argument('--cores-stage-1', type=int, default=8)
    args = parser.parse_args(argv)
    if min(args.num_alphas, args.workers, args.trajectories, args.cores_stage_1) < 1:
        parser.error('Counts must be positive')
    config = dict(vars(args), benchmark='non_markovian', system_cutoff=30, rc_cutoffs=[4, 6], hamiltonian_scale=1,
                  pre_times=PRE_TIMES.tolist(), fiducial_times=FIDUCIAL_TIMES.tolist())
    print(json.dumps(config, indent=2), flush=True)
    if args.dry_run:
        return
    output = prepare_output(args.output, config)
    alphas = sample_alphas(args.num_alphas, args.alpha_radius, args.train_manifest)
    save_manifest(output, alphas)
    for alpha in alphas:
        generate_alpha(alpha, output, args.trajectories, args.cores_stage_1, args.workers)
        print('Completed', alpha, flush=True)


if __name__ == '__main__':
    main()
