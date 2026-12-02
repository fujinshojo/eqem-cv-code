"""Plot ideal, noisy, CNN and Transformer Wigner snapshots at selected times."""
import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .constants import SCALE_FACTOR
from .evaluate import BENCHMARKS,predict
from .io import root_path,checked_checkpoint,writable_output

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--benchmark',choices=list(BENCHMARKS),required=True)
    ap.add_argument('--test-dir',required=True)
    ap.add_argument('--transformer-checkpoint',required=True)
    ap.add_argument('--cnn-checkpoint',required=True)
    ap.add_argument('--initial-state',choices=['reference','model'],default='reference')
    ap.add_argument('--times',default='2');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--output',required=True);ap.add_argument('--root');args=ap.parse_args()
    root=root_path(args.root);torch.set_num_threads(1)
    file=next(Path(args.test_dir).glob('*.npz'))
    with np.load(file,allow_pickle=False) as data:
        w=np.asarray(data['wigner_values'],dtype=np.float32);times=np.asarray(data['time_points'],dtype=np.float64)
    selected=[float(t) for t in args.times.split(',')];panels={}
    for name in BENCHMARKS[args.benchmark]:
        model,mean,std=checked_checkpoint(root,name,args.transformer_checkpoint if "transformer" in name else args.cnn_checkpoint);model.to(args.device);mean=mean.to(args.device);std=std.to(args.device)
        for t in selected:
            ti=int(np.argmin(abs(times-t)))
            if abs(float(times[ti])-t)>1e-5:raise ValueError('Requested time is absent')
            panels[name,t]=predict(model,name,mean,std,w[ti,1:6],float(times[ti]),args.device,benchmark=args.benchmark,initial_state=args.initial_state)
        del model
    fig,axes=plt.subplots(len(selected),4,figsize=(11,2.8*len(selected)),squeeze=False,layout='constrained')
    for i,t in enumerate(selected):
        ti=int(np.argmin(abs(times-t)));trans,cnn=BENCHMARKS[args.benchmark]
        images=[w[ti,0].reshape(48,48)/SCALE_FACTOR,w[ti,1].reshape(48,48)/SCALE_FACTOR,panels[cnn,t],panels[trans,t]]
        vmax=max(float(np.max(abs(x))) for x in images)
        for ax,label,image in zip(axes[i],['Ideal','Lowest-noise input','CNN concat','Transformer AdaLN'],images):
            im=ax.imshow(image,origin='lower',extent=[-4,4,-4,4],cmap='RdBu_r',vmin=-vmax,vmax=vmax)
            ax.set(title=f'{label}, t={t:g}',xlabel='q',ylabel='p');fig.colorbar(im,ax=ax,shrink=.75)
    out=writable_output(root,args.output);out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out);plt.close(fig);print(out)

if __name__=='__main__':main()
