# CV-QEM

Data generation, model architectures, training and evaluation for **Extrapolative Quantum Error Mitigation in Continuous-Variable Systems beyond the Training Horizon**.

The three examples are Markovian Kerr, Markovian driven squeezing, and a non-Markovian reaction-coordinate benchmark. Each uses a CNN baseline with concatenated time and a Transformer with AdaLN time conditioning.

## Installation

Use Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For GPU execution, install a CUDA-compatible PyTorch build.

## Code structure

```text
src/cvqem/
  datasets/
    train_markovian.py       Kerr and squeezing training datasets
    train_non_markovian.py   NM training dataset
    test_markovian.py        One Kerr or squeezing test state
    test_non_markovian.py    One NM test state
  models/
    cnn.py                   CNN baseline
    transformer_adaln.py     scOT backbone and Transformer–AdaLN
  train.py                   Shared training loop for both models and all examples
  evaluate.py                Single-state L1 evaluation
  physics.py                 Hamiltonian operators and RC propagation
  plot.py                    L1 curves
  snapshots.py               Wigner snapshots
configs/
  kerr.json
  squeezing.json
  non_markovian.json
results/reference/
  kerr.csv
  squeezing.csv
  non_markovian.csv
```

The three configurations contain the physical parameters, test initial state, model architecture and training settings. `physics.py` shares the operators and solver used by the dataset generators.

## Generate training data

Markovian Kerr and squeezing use the same training-data generator:

```bash
python -m cvqem.datasets.train_markovian --benchmark kerr --output generated/kerr/train
python -m cvqem.datasets.train_markovian --benchmark squeezing --output generated/squeezing/train
```

The NM generator performs stochastic reference pre-evolution followed by fiducial RC evolution:

```bash
python -m cvqem.datasets.train_non_markovian --output generated/non_markovian/train --trajectories 2000 --cores-stage-1 8 --workers 4
```

Training generation samples 20 initial coherent states and 21 pre-evolution times. The Markovian generator accepts `--workers` for parallel initial states; the NM generator uses it for parallel fiducial channels. `--train-manifest` accepts a CSV with `alpha_real` and `alpha_imag` columns. Add `--dry-run` to display the selected parameters.

## Generate a single-state test trajectory

```bash
python -m cvqem.datasets.test_markovian --benchmark kerr --output generated/kerr/test
python -m cvqem.datasets.test_markovian --benchmark squeezing --output generated/squeezing/test
python -m cvqem.datasets.test_non_markovian --output generated/non_markovian/test
```

Each command produces one `evolution.npz`, its grid, and a configuration file. The default initial states are α=0.80−0.45i for Kerr, α=0.63+1.23i for squeezing, and α=0.34+0.97i for NM. Use `--alpha-real` and `--alpha-imag` to select another single state. `--time-max` and `--num-times` set the trajectory sampling.

## Train

A shared entry point selects the model and benchmark:

```bash
python -m cvqem.train --benchmark squeezing --model transformer --data-dir generated/squeezing/train --output runs/squeezing_transformer
python -m cvqem.train --benchmark squeezing --model cnn --data-dir generated/squeezing/train --output runs/squeezing_cnn
```

The benchmark names are `kerr`, `squeezing`, and `non_markovian`. The default data directory is `generated/<benchmark>/train`. Architecture, seed, learning rate and batch size come from `configs/<benchmark>.json`. Training defaults to 750 epochs; `--epochs`, `--batch-size`, `--workers`, and `--device` provide overrides. Add `--dry-run` to display the configuration.

Both models learn the map from five fiducial noisy channels to the pre-fiducial reference state. Training uses the ten positive fiducial durations. The Transformer uses AdamW with 20 warmup epochs; the CNN uses Adam with 10 warmup epochs. Both use cosine annealing with warm restarts. Checkpoints and `loss_curves.csv` are saved directly in the specified output directory.

## Evaluate and plot

```bash
python -m cvqem.evaluate \
  --benchmark squeezing \
  --test-dir generated/squeezing/test \
  --transformer-checkpoint runs/squeezing_transformer/checkpoint_epoch_750.pth \
  --cnn-checkpoint runs/squeezing_cnn/checkpoint_epoch_750.pth \
  --times all --output results/squeezing.csv

python -m cvqem.plot --input results/squeezing.csv
```

The raw Wigner L1 error is the pixel mean of `abs(W_pred-W_ideal)` after reversing the `100π/2` storage scale. Training normalization is read from each checkpoint. For the Markovian reference curves, t=0 uses the initial noisy input; `--initial-state model` selects the model prediction method at that point. NM uses the model prediction method throughout. `cvqem.snapshots` uses the same test-data and checkpoint arguments to plot Wigner distributions at selected times.

## Main-text CSV data

| Example | Final curve data |
|---|---|
| Kerr | [results/reference/kerr.csv](results/reference/kerr.csv) |
| Driven squeezing | [results/reference/squeezing.csv](results/reference/squeezing.csv) |
| Non-Markovian | [results/reference/non_markovian.csv](results/reference/non_markovian.csv) |

Each CSV uses the same three columns: `time,model,L1`. The model names are `noisy`, `cnn`, and `transformer_adaln`. Each file contains 21 times from t=0 to t=2, with one row per model at each time. Evaluation outputs use this same format.

Plot all three reference curves with:

```bash
python -m cvqem.plot --reference --output results/reference_curves.pdf
```

## Physical settings

Kerr uses `H=1.2 a†²a²`. Driven squeezing uses

```math
H_{\mathrm{sys}}=-0.25a^{\dagger2}a^2+a^\dagger a+(a^{\dagger2}+a^2).
```

Markovian loss rates are `{0.3,0.4,0.5,0.6,0.7}` for Kerr and one third of these values for squeezing. Dephasing is one twentieth of loss.

The NM example uses system cutoff 30 and RC cutoffs 4×6. The RC frequency is `λ=π/2`, with `gL=sqrt(κλ/2)`, `gD=sqrt((κ/20)λ/2)` and vacuum damping `sqrt(λ)b`. The fiducial segments use `+Hsys+HRC+Hint` and `−Hsys+HRC+Hint`, with the same RC damping operators.

See [method details](docs/REPRODUCIBILITY.md) for array layout and normalization.

## License and attribution

Project code is distributed under Apache-2.0, subject to retained third-party notices. See [LICENSE](LICENSE), [NOTICE](NOTICE), and the Transformer source header for Hugging Face and ConvNeXt attribution. Please cite the CV-QEM paper and [Poseidon/scOT](https://github.com/camlab-ethz/poseidon) when using the backbone.
