"""Train the CNN baseline or Transformer–AdaLN on any of the three examples."""
import argparse
import csv
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from .io import root_path, writable_output
from .models.cnn import DAEM_UNet
from .models.transformer_adaln import TransformerAdaLN

BENCHMARKS = ['kerr', 'squeezing', 'non_markovian']


class TrainingDataset(Dataset):
    """Five noisy channels at positive duration -> pre-fiducial reference."""
    def __init__(self, data_dir):
        self.cache = {}
        self.samples = []
        for path in sorted(Path(data_dir).glob('*.npz')):
            with np.load(path, allow_pickle=False) as data:
                values = torch.from_numpy(data['wigner_values']).float()
                times = np.asarray(data['time_points'], dtype=np.float32)
            if values.shape != (len(times), 5, 2304):
                raise ValueError(f'Expected (time,5,2304) in {path}')
            self.cache[path.name] = values
            zero = int(np.argmin(abs(times)))
            self.samples.extend((path.name, i, zero, float(t)) for i, t in enumerate(times) if i != zero)
        if not self.samples:
            raise ValueError(f'No positive-duration training samples in {data_dir}')
        all_values = torch.cat([x.reshape(-1) for x in self.cache.values()])
        self.mean = all_values.mean()
        self.std = all_values.std().clamp_min(1e-6)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, i, zero, t = self.samples[index]
        values = self.cache[name]
        inputs = ((values[i] - self.mean) / self.std).reshape(5, 48, 48)
        target = ((values[zero, 0] - self.mean) / self.std).reshape(1, 48, 48)
        return inputs, torch.tensor(t, dtype=torch.float32), target


class TimeGroupedBatchSampler(Sampler):
    """Shuffle durations, then shuffle examples within each duration."""
    def __init__(self, samples, batch_size):
        self.batch_size = batch_size
        self.groups = {}
        for i, sample in enumerate(samples):
            self.groups.setdefault(round(sample[3], 2), []).append(i)
        self.keys = sorted(self.groups)

    def __iter__(self):
        keys = list(self.keys)
        random.shuffle(keys)
        for key in keys:
            indices = list(self.groups[key])
            random.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start:start + self.batch_size]

    def __len__(self):
        return sum((len(v) + self.batch_size - 1) // self.batch_size for v in self.groups.values())


def build_model(kind, config):
    if kind == 'cnn':
        return DAEM_UNet(num_noise_channels=5)
    keys = ['num_noise_channels', 'patch_size', 'embed_dim', 'depths', 'num_heads', 'window_size']
    return TransformerAdaLN(**{k: config[k] for k in keys})


def optimizer_and_scheduler(model, kind, lr):
    if kind == 'transformer':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        warmup, minimum = 20, 1e-5
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
        warmup, minimum = 10, 1e-6
    scheduler = SequentialLR(optimizer, [LinearLR(optimizer, start_factor=.01, total_iters=warmup),
                                       CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=minimum)], milestones=[warmup])
    return optimizer, scheduler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=BENCHMARKS, required=True)
    parser.add_argument('--model', choices=['transformer', 'cnn'], required=True)
    parser.add_argument('--data-dir')
    parser.add_argument('--output', required=True)
    parser.add_argument('--root')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--gpu')
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    root = root_path(args.root)
    benchmark = json.loads((root / 'configs' / f'{args.benchmark}.json').read_text())
    config = dict(benchmark['models'][args.model])
    config.update(benchmark=args.benchmark, model=args.model, epochs=args.epochs or benchmark['epochs'],
                  data_dir=str(Path(args.data_dir).resolve() if args.data_dir else root / 'generated' / args.benchmark / 'train'))
    config['batch_size'] = args.batch_size or config['batch_size']
    if config['epochs'] < 1 or config['batch_size'] < 1 or args.save_every < 1 or args.workers < 0:
        parser.error('epochs, batch-size, save-every must be positive; workers must be nonnegative')
    out = writable_output(root, args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose an empty or new training output directory')
    print(json.dumps(config, indent=2), flush=True)
    if args.dry_run:
        return
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8:
        torch.set_float32_matmul_precision('high')
    dataset = TrainingDataset(config['data_dir'])
    loader = DataLoader(dataset, batch_sampler=TimeGroupedBatchSampler(dataset.samples, config['batch_size']),
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    model = build_model(args.model, config).to(device)
    optimizer, scheduler = optimizer_and_scheduler(model, args.model, config['lr'])
    config.update(normalization={'mean': float(dataset.mean), 'std': float(dataset.std)},
                  num_samples=len(dataset), params=sum(p.numel() for p in model.parameters()))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    writer = SummaryWriter(log_dir=str(out / 'logs'))
    criterion = nn.L1Loss()
    with (out / 'loss_curves.csv').open('w', newline='') as f:
        csv_writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'learning_rate'])
        csv_writer.writeheader()
        for epoch in range(config['epochs']):
            model.train(); total = 0.
            for step, (inputs, times, targets) in enumerate(tqdm(loader, desc=f"{args.model} epoch {epoch + 1}/{config['epochs']}")):
                inputs, times, targets = inputs.to(device), times.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                if args.model == 'transformer':
                    result = model(inputs, times, targets, torch.zeros_like(times))
                    loss = result.loss if result.loss is not None else criterion(result.output, targets)
                else:
                    loss = criterion(model(inputs, times), targets)
                loss.backward(); optimizer.step(); total += float(loss.item())
                writer.add_scalar('Loss/train_step', loss.item(), epoch * len(loader) + step)
            average = total / len(loader)
            scheduler.step()
            csv_writer.writerow(dict(epoch=epoch + 1, train_loss=average, learning_rate=scheduler.get_last_lr()[0])); f.flush()
            writer.add_scalar('Loss/train_epoch', average, epoch + 1)
            if (epoch + 1) % args.save_every == 0 or epoch + 1 == config['epochs']:
                torch.save(dict(epoch=epoch, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                                scheduler_state_dict=scheduler.state_dict(), stats={'mean': dataset.mean, 'std': dataset.std}, run_config=config),
                           out / f'checkpoint_epoch_{epoch + 1}.pth')
    writer.close()


if __name__ == '__main__':
    main()
