"""Evaluate a locally generated trajectory with locally trained models."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .constants import SCALE_FACTOR
from .io import root_path, checked_checkpoint, writable_output

BENCHMARKS = {name: ['transformer_adaln', 'cnn_baseline'] for name in ['kerr', 'squeezing', 'non_markovian']}


def predict(model, name, mean, std, stack, t, device, benchmark=None, initial_state='reference'):
    # The main-text Markovian curves use the initial input at t=0.
    if initial_state == 'reference' and benchmark in ['kerr', 'squeezing'] and abs(t) < 1e-8:
        return stack[0].reshape(48,48).astype(np.float64) / SCALE_FACTOR
    x = (torch.from_numpy(stack.copy()).float().reshape(5,48,48).to(device) - mean) / std
    with torch.inference_mode():
        if "transformer" in name:
            y = model.predict_ideal_state2(x, T=float(t), step_size=float(t)).reshape(48,48)
        else:
            y = model(x[None], torch.tensor([[float(t)]], device=device)).squeeze()
        return ((y * std + mean).cpu().numpy() / SCALE_FACTOR).astype(np.float64)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", choices=list(BENCHMARKS), required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--transformer-checkpoint", required=True)
    ap.add_argument("--cnn-checkpoint", required=True)
    ap.add_argument("--root")
    ap.add_argument("--initial-state", choices=["reference", "model"], default="reference", help="Markovian t=0: initial input for the reference curves, or the model prediction method")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--times", default="1,2", help="Comma-separated physical times; use all for 0<=t<=2")
    ap.add_argument("--output", default="results/main_text.csv")
    args=ap.parse_args();root=root_path(args.root)
    torch.set_num_threads(1)
    if args.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    rows=[];selected=[args.benchmark]
    for bench in selected:
        files=sorted(Path(args.test_dir).glob("*.npz"))
        if len(files)!=1:raise ValueError(f"Expected exactly one main-text test state for {bench}")
        with np.load(files[0],allow_pickle=False) as data:
            w=np.asarray(data["wigner_values"],dtype=np.float32);ts=np.asarray(data["time_points"],dtype=np.float64);loss=np.asarray(data["loss_rates"],dtype=np.float64)
        ci=int(np.argmin(abs(loss)));noisy=[i for i in range(len(loss)) if i!=ci]
        assert len(noisy)==5
        requested=[float(t) for t in ts if t<=2+1e-5] if args.times=="all" else [float(t) for t in args.times.split(",")]
        for t in requested:
            ti=int(np.argmin(abs(ts-t)));actual=float(ts[ti])
            if abs(actual-t)>1e-5:raise ValueError(f"Time {t} not in {bench} data")
            ideal=w[ti,ci].reshape(48,48).astype(np.float64)/SCALE_FACTOR
            baseline=w[ti,noisy[0]].reshape(48,48).astype(np.float64)/SCALE_FACTOR
            rows.append(dict(time=actual,model='noisy',L1=float(np.mean(abs(baseline-ideal)))))
        for name in BENCHMARKS[bench]:
            model,mean,std=checked_checkpoint(root,name,args.transformer_checkpoint if "transformer" in name else args.cnn_checkpoint);model.to(args.device);mean=mean.to(args.device);std=std.to(args.device)
            for t in requested:
                ti=int(np.argmin(abs(ts-t)));actual=float(ts[ti])
                if abs(actual-t)>1e-5:raise ValueError(f"Time {t} not in {bench} data")
                pred=predict(model,name,mean,std,w[ti,noisy],actual,args.device,benchmark=bench,initial_state=args.initial_state)
                ideal=w[ti,ci].reshape(48,48).astype(np.float64)/SCALE_FACTOR
                if not np.isfinite(pred).all():raise ValueError("Non-finite model output")
                rows.append(dict(time=actual,model='transformer_adaln' if 'transformer' in name else 'cnn',L1=float(np.mean(abs(pred-ideal)))))
            del model
    order={'noisy':0,'cnn':1,'transformer_adaln':2}
    rows.sort(key=lambda r:(r['time'],order[r['model']]))
    out=writable_output(root,args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=['time','model','L1'],lineterminator='\n');wr.writeheader();wr.writerows(rows)
    print(json.dumps({"output":str(out),"rows":rows},indent=2))

if __name__=="__main__":main()
