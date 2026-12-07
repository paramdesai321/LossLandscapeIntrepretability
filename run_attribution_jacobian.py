#!/usr/bin/env python3
"""Directional IG Jacobian sweep. Keep beside the original Hessian script."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import run_hessian_top_eigenvector_sensitivity as base


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir', type=Path, required=True)
    p.add_argument('--hessian-subset-dir', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('./data'))
    p.add_argument('--epochs', type=int, nargs='+', default=[100,150,200,250,300])
    p.add_argument('--epsilons', type=float, nargs='+', default=[.0005,.001,.002])
    p.add_argument('--directions', nargs='+', choices=['hessian_top','gradient','random'], default=['hessian_top','gradient','random'])
    p.add_argument('--random-directions', type=int, default=1)
    p.add_argument('--hessian-max-samples', type=int, default=1024)
    p.add_argument('--hessian-batch-size', type=int, default=128)
    p.add_argument('--lanczos-steps', type=int, default=20)
    p.add_argument('--attribution-indices-file', type=Path)
    p.add_argument('--images-per-class', type=int, default=10)
    p.add_argument('--ig-steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cpu','cuda','mps'], default='cpu')
    p.add_argument('--save-maps', action='store_true')
    a = p.parse_args()
    if min(a.epsilons)<=0 or min(a.random_directions,a.ig_steps,a.hessian_batch_size)<1:
        p.error('Positive epsilons, random-directions, ig-steps and batch size required')
    return a


def loss_gradient(model, params, loader, count, device):
    g = torch.zeros_like(base.model_parameter_vector(params))
    for x,y in loader:
        y = y.to(device)
        loss = F.cross_entropy(model(x.to(device)), y)
        grad = torch.autograd.grad(loss, params)
        g.add_(base.flatten_tensors(grad).detach(), alpha=y.numel()/count)
    return g


def metrics(a, plus, minus, delta):
    a,p,m = [np.asarray(x,dtype=np.float64).ravel() for x in (a,plus,minus)]
    j = (p-m)/(2*delta)
    n = np.linalg.norm(a)
    norm = np.linalg.norm(j)
    if n > 1e-12:
        u = a/n
        orientation = np.linalg.norm(j-u*np.dot(u,j))/n
        relative = norm/n
    else:
        orientation = relative = np.nan
    cosine = np.mean([1-base.safe_cosine(a,b) for b in (p,m)])
    return dict(jacobian_norm=float(norm), relative_jacobian_norm=float(relative),
                orientation_sensitivity=float(orientation), cosine_distance=float(cosine),
                cosine_local_prediction=float(.5*delta**2*orientation**2),
                attribution_norm=float(n))


def evaluate(model, params, state, vector, images, device, steps):
    base.restore_checkpoint_state(model,state)
    base.set_parameter_vector(params,vector)
    result = []
    for idx,x,y in images:
        with torch.no_grad():
            logits = model(x.unsqueeze(0).to(device))[0].cpu().numpy()
        a = base.compute_ig_map(model,x,y,device,steps)
        result.append(dict(signed=a['signed_map'], spatial=a['primary_map'], logits=logits,
                           ig_error=a['convergence_error']))
    return result


def summarize(rows, metadata):
    result = dict(metadata, num_images=len(rows))
    for key in rows[0]:
        if key in metadata or key in ('image_index','target'): continue
        values = np.asarray([r[key] for r in rows],dtype=float)
        valid = values[np.isfinite(values)]
        result['mean_'+key] = float(valid.mean()) if len(valid) else np.nan
        result['std_'+key] = float(valid.std(ddof=1)) if len(valid)>1 else np.nan
        result['valid_'+key] = len(valid)
    return result


def main():
    a = arguments()
    base.seed_everything(a.seed)
    device = base.choose_device(a.device)
    train,test = base.make_cifar_datasets(a)
    loader,count,indices = base.prepare_fixed_subsets(a,train,test)
    images = [(i,*test[i]) for i in indices]
    model = base.ResNet(num_classes=10,n=9).to(device).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    criterion = torch.nn.CrossEntropyLoss()
    rows, summaries = [], []
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    (a.output_dir/'run_config.json').write_text(json.dumps(config,indent=2))
    for epoch in sorted(set(a.epochs)):
        base.load_checkpoint(model,base.checkpoint_path(a.checkpoint_dir,epoch),device)
        state = base.clone_state_dict(model)
        theta = base.model_parameter_vector(params)
        theta_norm = float(theta.norm().item())
        loss0 = base.evaluate_loss(model,loader,criterion,device)
        g = loss_gradient(model,params,loader,count,device)
        gnorm = float(g.norm().item())
        hvp = base.make_hvp_function(model,params,loader,count,criterion,device)
        eig = base.lanczos_top_eigenpair(hvp,theta.numel(),a.lanczos_steps,a.seed,device,theta.dtype)
        top = eig['top_vector']
        # Orient the eigenvector towards positive first-order loss change.
        if torch.dot(top,g).item()<0: top = -top
        directions = {}
        if 'hessian_top' in a.directions: directions['hessian_top'] = top
        if 'gradient' in a.directions and gnorm>1e-12: directions['gradient'] = g/gnorm
        elif 'gradient' in a.directions: print('Skipping near-zero gradient direction')
        if 'random' in a.directions:
            rng = torch.Generator(device='cpu').manual_seed(a.seed+1)
            for i in range(a.random_directions):
                v = torch.randn(theta.numel(),generator=rng,dtype=theta.dtype).to(device)
                directions[f'random_{i}'] = v/v.norm()
        center = evaluate(model,params,state,theta,images,device,a.ig_steps)
        print(f'Epoch {epoch}: lambda_max={eig["top_eigenvalue"]:.6g}, gradient norm={gnorm:.6g}',flush=True)
        for name,v in directions.items():
            base.restore_checkpoint_state(model,state)
            slope = float(torch.dot(g,v).item())
            curvature = float(torch.dot(v,hvp(v)).item()) if name!='hessian_top' else eig['rayleigh_quotient']
            np.save(a.output_dir/f'direction_{epoch}_{name}.npy',v.detach().cpu().numpy())
            for eps in sorted(set(a.epsilons)):
                d = eps*theta_norm
                loss = base.evaluate_top_direction_loss_response(model,params,state,theta,v,loss0,loader,criterion,device,eps)
                plus = evaluate(model,params,state,theta+d*v,images,device,a.ig_steps)
                minus = evaluate(model,params,state,theta-d*v,images,device,a.ig_steps)
                base.restore_checkpoint_state(model,state)
                meta = dict(epoch=epoch,direction=name,epsilon=eps,delta=d,parameter_norm=theta_norm,
                            lambda_max=eig['top_eigenvalue'],eigenvector_relative_residual=eig['relative_residual'],
                            gradient_norm=gnorm,directional_gradient=slope,directional_curvature=curvature,
                            abs_alignment_hessian=float(torch.dot(v,top).abs().item()),
                            center_loss=loss0,plus_loss=loss['plus_loss'],minus_loss=loss['minus_loss'],
                            fd_gradient=loss['directional_slope'],fd_curvature=loss['symmetric_directional_curvature'],
                            first_order_loss_change=d*slope,second_order_loss_change=.5*d*d*curvature,
                            max_observed_loss_increase=max(loss['plus_loss'],loss['minus_loss'])-loss0,
                            plus_taylor_residual=loss['plus_loss']-loss0-d*slope-.5*d*d*curvature,
                            minus_taylor_residual=loss['minus_loss']-loss0+d*slope-.5*d*d*curvature)
                group = []
                for (idx,x,y),c,p,m in zip(images,center,plus,minus):
                    row = dict(meta,image_index=idx,target=y)
                    row.update(metrics(c['signed'],p['signed'],m['signed'],d))
                    row.update({'spatial_'+k:v for k,v in metrics(c['spatial'],p['spatial'],m['spatial'],d).items()})
                    j = (p['logits'].astype(float)-m['logits'].astype(float))/(2*d)
                    row.update(output_jacobian_norm=float(np.linalg.norm(j)),target_logit_derivative=float(j[y]),
                               prediction_agreement=float(((c['logits'].argmax()==p['logits'].argmax())+0.0 + (c['logits'].argmax()==m['logits'].argmax()))/2),
                               ig_error_center=c['ig_error'],ig_error_plus=p['ig_error'],ig_error_minus=m['ig_error'])
                    group.append(row)
                rows.extend(group)
                summaries.append(summarize(group,meta))
                if a.save_maps:
                    np.savez_compressed(a.output_dir/f'maps_{epoch}_{name}_{eps:g}.npz',image_indices=indices,delta=d,
                        **{f'{label}_{key}':np.stack([r[key] for r in values]) for label,values in [('center',center),('plus',plus),('minus',minus)] for key in ['signed','spatial','logits']})
                base.write_csv(a.output_dir/'per_image_jacobian.csv',rows)
                base.write_csv(a.output_dir/'epoch_summary.csv',summaries)
                print(f'  {name}, eps={eps:g}: mean J norm={summaries[-1]["mean_jacobian_norm"]:.6g}',flush=True)
    print('Saved results to',a.output_dir)

if __name__=='__main__':
    main()
