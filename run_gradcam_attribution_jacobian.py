#!/usr/bin/env python3
"""Directional Grad-CAM Jacobian sweep using top Hessian, gradient, and random parameter directions."""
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
    p.add_argument('--epochs', type=int, nargs='+', default=[50,100,150,200,250,300])
    p.add_argument('--epsilons', type=float, nargs='+', default=[.0005])
    p.add_argument('--directions', nargs='+', choices=['hessian_top','gradient','random'], default=['hessian_top','gradient','random'])
    p.add_argument('--random-directions', type=int, default=25)
    p.add_argument('--hessian-max-samples', type=int, default=1024)
    p.add_argument('--hessian-batch-size', type=int, default=128)
    p.add_argument('--lanczos-steps', type=int, default=40)
    p.add_argument('--top-k-eigenvectors', type=int, default=3)
    p.add_argument('--eigen-residual-tol', type=float, default=0.01)
    p.add_argument('--attribution-indices-file', type=Path)
    p.add_argument('--images-per-class', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cpu','cuda','mps'], default='cpu')
    p.add_argument('--save-maps', action='store_true')
    a = p.parse_args()
    if min(a.epsilons)<=0 or min(a.random_directions,a.hessian_batch_size)<1:
        p.error('Positive epsilons, random-directions and batch size required')
    if not 1 <= a.top_k_eigenvectors <= a.lanczos_steps or a.lanczos_steps < 2 or a.eigen_residual_tol <= 0:
        p.error('Require 1 <= top-k <= Lanczos steps, at least two steps, and positive residual tolerance')
    return a



def lanczos_top_eigenpairs(
    hvp,
    k: int,
    dimension: int,
    steps: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    """Estimate the k largest algebraic Hessian eigenpairs in one Lanczos run.

    Lanczos only calls HVPs.  It never constructs the dense Hessian, which is
    essential because the model has hundreds of thousands of parameters.
    """

    if steps < 2:
        raise ValueError("--lanczos-steps must be at least 2.")

    torch.manual_seed(seed)
    q = torch.randn(dimension, device=device, dtype=dtype)
    q = q / torch.linalg.vector_norm(q)

    previous_q = torch.zeros_like(q)
    previous_beta = torch.zeros((), device=device, dtype=dtype)

    basis: list[torch.Tensor] = []
    diagonal: list[torch.Tensor] = []
    off_diagonal: list[torch.Tensor] = []

    for iteration in range(steps):
        z = hvp(q)

        if iteration > 0:
            z = z - previous_beta * previous_q

        alpha = torch.dot(q, z)
        z = z - alpha * q

        # Full reorthogonalization is more stable than relying only on the
        # three-term Lanczos recurrence when eigenvalues are clustered.
        for _ in range(2):
            for basis_vector in basis:
                z = z - torch.dot(basis_vector, z) * basis_vector

        beta = torch.linalg.vector_norm(z)

        basis.append(q.detach().clone())
        diagonal.append(alpha.detach())

        if float(beta.item()) < 1e-7 or iteration == steps - 1:
            break

        off_diagonal.append(beta.detach())
        previous_q = q
        previous_beta = beta
        q = z / beta

    tridiagonal = torch.diag(torch.stack(diagonal))
    if off_diagonal:
        off = torch.stack(off_diagonal)
        tridiagonal = tridiagonal + torch.diag(off, diagonal=1)
        tridiagonal = tridiagonal + torch.diag(off, diagonal=-1)

    ritz_values, ritz_vectors = torch.linalg.eigh(tridiagonal.detach().cpu())
    basis_matrix = torch.stack(basis, dim=1).detach().cpu()

    if len(ritz_values) < k:
        raise RuntimeError(f"Lanczos terminated with only {len(ritz_values)} Ritz vectors; requested {k}")
    vectors_cpu = basis_matrix @ ritz_vectors[:, -k:].flip(1)
    pairs = []
    for i in range(k):
        v = vectors_cpu[:, i].to(device=device, dtype=dtype)
        v = v / v.norm()
        hv = hvp(v)
        rayleigh = torch.dot(v, hv)
        residual = (hv - rayleigh * v).norm()
        pairs.append(dict(rank=i+1, eigenvalue=float(ritz_values[-1-i]),
                          rayleigh_quotient=float(rayleigh.item()),
                          relative_residual=float((residual / rayleigh.abs().clamp_min(1e-12)).item()),
                          absolute_residual=float(residual.item()), vector=v.detach()))
    return dict(pairs=pairs, ritz_values=ritz_values.numpy(), iterations=len(ritz_values))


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


def compute_gradcam_maps(model, target_layer, image, target, device):
    """Return raw and max-normalized target-class Grad-CAM maps at input resolution.

    raw_map is ReLU(CAM) after bilinear upsampling but before visualization
    normalization. normalized_map is raw_map / max(raw_map), matching the
    project's previous Grad-CAM spatial comparison protocol.
    """
    activations = {}
    gradients = {}

    def save_activations(_module, _inputs, output):
        if isinstance(output, tuple):
            output = output[0]
        activations['value'] = output

    def save_gradients(_module, _grad_input, grad_output):
        if grad_output[0] is not None:
            gradients['value'] = grad_output[0]

    fh = target_layer.register_forward_hook(save_activations)
    bh = target_layer.register_full_backward_hook(save_gradients)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        inp = image.unsqueeze(0).to(device)
        logits = model(inp)
        logits[0, int(target)].backward()
        if 'value' not in activations or 'value' not in gradients:
            raise RuntimeError('Grad-CAM hooks did not capture activation and gradient.')
        activation = activations['value']
        gradient = gradients['value']
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode='bilinear', align_corners=False)
        raw = cam.detach().cpu().float().numpy()[0, 0]
        maximum = float(raw.max()) if raw.size else 0.0
        normalized = raw / maximum if maximum > 1e-12 else np.zeros_like(raw)
        return raw.astype(np.float32), normalized.astype(np.float32)
    finally:
        fh.remove()
        bh.remove()
        model.zero_grad(set_to_none=True)


def evaluate(model, params, state, vector, images, device, target_layer):
    base.restore_checkpoint_state(model,state)
    base.set_parameter_vector(params,vector)
    result = []
    for idx,x,y in images:
        with torch.no_grad():
            logits = model(x.unsqueeze(0).to(device))[0].cpu().numpy()
        raw, normalized = compute_gradcam_maps(model,target_layer,x,y,device)
        result.append(dict(raw=raw, normalized=normalized, logits=logits))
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
    target_layer = base.resolve_gradcam_layer(model)
    params = [p for p in model.parameters() if p.requires_grad]
    criterion = torch.nn.CrossEntropyLoss()
    rows, summaries, eigen_rows = [], [], []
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
        eig = lanczos_top_eigenpairs(hvp,a.top_k_eigenvectors,theta.numel(),a.lanczos_steps,a.seed,device,theta.dtype)
        pairs = eig['pairs']
        directions, eigen_by_name = {}, {}
        for pair in pairs:
            v = pair['vector']
            if torch.dot(v,g).item()<0: v = -v
            pair['vector'] = v
            name = f"hessian_top_{pair['rank']}"
            eigen_by_name[name] = pair
            if 'hessian_top' in a.directions: directions[name] = v
            ok = pair['relative_residual'] <= a.eigen_residual_tol
            eigen_rows.append(dict(epoch=epoch, direction=name, lanczos_iterations=eig['iterations'],
                residual_pass=ok, **{key:value for key,value in pair.items() if key!='vector'}))
            print(f"  {name}: Ritz={pair['eigenvalue']:.6g}, residual={pair['relative_residual']:.3g}" + ('' if ok else ' WARNING: eigenpair not converged'), flush=True)
        top = pairs[0]['vector']
        base.write_csv(a.output_dir/'eigenpair_diagnostics.csv',eigen_rows)
        np.save(a.output_dir/f'ritz_values_{epoch}.npy',eig['ritz_values'])
        q = torch.stack([pair['vector'] for pair in pairs])
        np.save(a.output_dir/f'eigenvector_gram_{epoch}.npy',(q @ q.T).detach().cpu().numpy())
        del q
        if 'gradient' in a.directions and gnorm>1e-12: directions['gradient'] = g/gnorm
        elif 'gradient' in a.directions: print('Skipping near-zero gradient direction')
        if 'random' in a.directions:
            rng = torch.Generator(device='cpu').manual_seed(a.seed+1)
            for i in range(a.random_directions):
                v = torch.randn(theta.numel(),generator=rng,dtype=theta.dtype).to(device)
                directions[f'random_{i}'] = v/v.norm()
        center = evaluate(model,params,state,theta,images,device,target_layer)
        print(f'Epoch {epoch}: lambda_max={pairs[0]["eigenvalue"]:.6g}, gradient norm={gnorm:.6g}',flush=True)
        for name,v in directions.items():
            base.restore_checkpoint_state(model,state)
            slope = float(torch.dot(g,v).item())
            pair = eigen_by_name.get(name)
            curvature = pair['rayleigh_quotient'] if pair else float(torch.dot(v,hvp(v)).item())
            np.save(a.output_dir/f'direction_{epoch}_{name}.npy',v.detach().cpu().numpy())
            for eps in sorted(set(a.epsilons)):
                d = eps*theta_norm
                loss = base.evaluate_top_direction_loss_response(model,params,state,theta,v,loss0,loader,criterion,device,eps)
                plus = evaluate(model,params,state,theta+d*v,images,device,target_layer)
                minus = evaluate(model,params,state,theta-d*v,images,device,target_layer)
                base.restore_checkpoint_state(model,state)
                meta = dict(epoch=epoch,direction=name,epsilon=eps,delta=d,parameter_norm=theta_norm,
                            lambda_max=pairs[0]['eigenvalue'],
                            eigen_rank=pair['rank'] if pair else np.nan,
                            eigenvalue=pair['eigenvalue'] if pair else np.nan,
                            eigenvector_relative_residual=pair['relative_residual'] if pair else np.nan,
                            top_eigenvector_relative_residual=pairs[0]['relative_residual'],
                            eigenpair_residual_pass=float(pair['relative_residual']<=a.eigen_residual_tol) if pair else np.nan,
                            gradient_norm=gnorm,directional_gradient=slope,directional_curvature=curvature,
                            abs_alignment_hessian=float(torch.dot(v,top).abs().item()),
                            center_loss=loss0,plus_loss=loss['plus_loss'],minus_loss=loss['minus_loss'],
                            fd_gradient=loss['directional_slope'],fd_curvature=loss['symmetric_directional_curvature'],
                            first_order_loss_change=d*slope,second_order_loss_change=.5*d*d*curvature,
                            max_observed_loss_increase=max(loss['plus_loss'],loss['minus_loss'])-loss0,
                            plus_taylor_residual=loss['plus_loss']-loss0-d*slope-.5*d*d*curvature,
                            minus_taylor_residual=loss['minus_loss']-loss0+d*slope-.5*d*d*curvature)
                meta.update({f"abs_alignment_hessian_{p['rank']}":float(torch.dot(v,p['vector']).abs().item()) for p in pairs})
                group = []
                for (idx,x,y),c,p,m in zip(images,center,plus,minus):
                    row = dict(meta,image_index=idx,target=y)
                    # Primary Grad-CAM Jacobian: raw ReLU CAM before max-normalization.
                    row.update(metrics(c['raw'],p['raw'],m['raw'],d))
                    # Normalized map metrics match the visualization/sensitivity protocol
                    # used by the project's earlier Grad-CAM experiments.
                    row.update({'normalized_'+k:v for k,v in metrics(c['normalized'],p['normalized'],m['normalized'],d).items()})
                    j = (p['logits'].astype(float)-m['logits'].astype(float))/(2*d)
                    row.update(output_jacobian_norm=float(np.linalg.norm(j)),target_logit_derivative=float(j[y]),
                               prediction_agreement=float(((c['logits'].argmax()==p['logits'].argmax())+0.0 + (c['logits'].argmax()==m['logits'].argmax()))/2))
                    group.append(row)
                rows.extend(group)
                summaries.append(summarize(group,meta))
                if a.save_maps:
                    np.savez_compressed(a.output_dir/f'maps_{epoch}_{name}_{eps:g}.npz',image_indices=indices,delta=d,
                        **{f'{label}_{key}':np.stack([r[key] for r in values]) for label,values in [('center',center),('plus',plus),('minus',minus)] for key in ['raw','normalized','logits']})
                base.write_csv(a.output_dir/'per_image_jacobian.csv',rows)
                base.write_csv(a.output_dir/'epoch_summary.csv',summaries)
                print(f'  {name}, eps={eps:g}: mean raw Grad-CAM J norm={summaries[-1]["mean_jacobian_norm"]:.6g}, mean normalized J norm={summaries[-1]["mean_normalized_jacobian_norm"]:.6g}',flush=True)
    print('Saved results to',a.output_dir)

if __name__=='__main__':
    main()
