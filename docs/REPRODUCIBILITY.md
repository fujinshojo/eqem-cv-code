# Method details

## Training and test arrays

The two `datasets/train_*.py` programs generate DAEM pairs from 20 initial coherent states and 21 pre-evolution reference times in [0,1]. For each reference, eleven fiducial durations span [0,1] and five noise strengths form the input channels. The common training loader uses the ten positive durations, giving 4200 samples.

Training arrays have shape `(11,5,2304)`. Each `datasets/test_*.py` command generates a single initial state's target-process trajectory with shape `(num_times,6,2304)`: channel zero is the ideal trajectory and channels 1–5 are noisy observations. The grid is 48×48 over [-4,4]². Stored Wigner values are multiplied by `100π/2`.

The training target is channel zero at fiducial duration zero, representing the pre-fiducial reference. This reference may include environmental noise accumulated before the fiducial sequence. Ideal target-process trajectories provide the evaluation reference.

## Shared training procedure

`train.py` contains the dataset loader, time-grouped batch sampler and training loop. A scalar mean and standard deviation are calculated over all stored training arrays, including the zero-duration references. Samples are grouped by fiducial duration; duration groups and examples within each group are shuffled each epoch.

The CNN and Transformer both minimize normalized pixel L1 loss. The CNN uses Adam with zero weight decay, 10 warmup epochs and minimum learning rate 1e-6. The Transformer uses AdamW with weight decay 0.01, 20 warmup epochs and minimum learning rate 1e-5. Warmup starts at 0.01 times the configured learning rate. Cosine warm restarts use T0=50 and Tmult=2, and the scheduler advances each epoch.

Checkpoint files store model parameters, optimizer and scheduler states, normalization statistics and the selected run configuration. The evaluation loader applies the saved mean and standard deviation, restores Wigner amplitudes, and computes the raw signed-array L1 error.

## Models

`models/cnn.py` defines the convolutional baseline with a spatial time channel. `models/transformer_adaln.py` contains the scOT backbone and the five-channel `TransformerAdaLN` wrapper. Its stage depths are [2,2,6,2], attention heads [2,4,8,16], patch size 2, embedding dimension 32 and configured window size 8. Model state-dictionary parameter names match the main-text architecture.

## Dynamics

The driven-squeezing Hamiltonian has coefficients (-0.25,1,1) in the basis `(a†²a², a†a, a†²+a²)`. Markovian training first evolves the reference under the lowest noise rate, then applies +H and −H for half of each fiducial duration with the same dissipators.

NM uses system cutoff 30 and RC cutoffs 4 and 6. The training generator performs 2000-trajectory QuTiP pre-evolution and retains the joint system–RC density matrices. Fiducial propagation uses their full correlations and the sparse Liouvillian in `physics.py`. The two segments reverse Hsys while retaining HRC, Hint and RC damping. Deterministic propagation uses `scipy.sparse.linalg.expm_multiply`.

## Reference curves

The three CSVs in `results/reference/` hold the final main-text L1 curves, with 21 time points and three model/baseline series per example. All three files and newly evaluated curves use `time,model,L1`, with model names `noisy`, `cnn`, and `transformer_adaln`. The L1 values retain their full source precision. At t=0 the Markovian reference curves use the initial noisy input, while NM uses the model prediction method. Evaluation follows this convention by default; `--initial-state model` selects the model prediction method at every time. `plot.py --reference` reads the three L1 series directly. CPU and CUDA kernels can produce small floating-point differences in newly evaluated curves.
