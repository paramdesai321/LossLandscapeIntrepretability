#!/usr/bin/env python3
"""Plot directional Jacobian trajectories and finite-difference convergence."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--epsilon',type=float,default=.001)
    a=p.parse_args()
    with (a.input_dir/'epoch_summary.csv').open() as f: rows=list(csv.DictReader(f))
    selected=[r for r in rows if np.isclose(float(r['epsilon']),a.epsilon,rtol=1e-8,atol=0)]
    if not selected: p.error('Requested epsilon not found')
    out=a.input_dir/'plots'; out.mkdir(exist_ok=True)
    directions=sorted({r['direction'] for r in selected})
    keys=['mean_jacobian_norm','mean_relative_jacobian_norm','mean_orientation_sensitivity','mean_spatial_orientation_sensitivity','mean_output_jacobian_norm','mean_prediction_agreement','directional_curvature','directional_gradient','first_order_loss_change','second_order_loss_change','max_observed_loss_increase']
    correlations=[]
    for key in keys:
        fig,ax=plt.subplots(figsize=(8,5))
        for direction in directions:
            group=sorted([r for r in selected if r['direction']==direction],key=lambda r:int(r['epoch']))
            x=[int(r['epoch']) for r in group]; y=np.array([float(r[key]) for r in group]); h=np.array([float(r['lambda_max']) for r in group])
            ax.plot(x,y,'o-',label=direction)
            valid=np.isfinite(y)&np.isfinite(h)
            corr=np.corrcoef(h[valid],y[valid])[0,1] if valid.sum()>1 and np.std(h[valid])>0 and np.std(y[valid])>0 else np.nan
            correlations.append(dict(metric=key,direction=direction,epsilon=a.epsilon,n=int(valid.sum()),pearson_with_lambda_max=corr))
        ax.set(xlabel='Epoch',ylabel=key.replace('_',' ')); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/f'{key}.png',dpi=200); plt.close(fig)
    with (out/'correlations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(correlations[0])); w.writeheader(); w.writerows(correlations)
    for direction in directions:
        fig,ax=plt.subplots(figsize=(8,5))
        for epoch in sorted({int(r['epoch']) for r in rows if r['direction']==direction}):
            group=sorted([r for r in rows if r['direction']==direction and int(r['epoch'])==epoch],key=lambda r:float(r['epsilon']))
            ax.plot([float(r['epsilon']) for r in group],[float(r['mean_jacobian_norm']) for r in group],'o-',label=str(epoch))
        ax.set(xscale='log',xlabel='Relative epsilon',ylabel='Mean directional Jacobian norm'); ax.legend(title='Epoch'); fig.tight_layout(); fig.savefig(out/f'convergence_{direction}.png',dpi=200); plt.close(fig)
    print('Saved plots and correlations to',out)

if __name__=='__main__': main()
