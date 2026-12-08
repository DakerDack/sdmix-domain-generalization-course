"""Strictly preregistered V3 source development. No independent-target reader."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from src.algorithms.sdmix import SEMANTIC, class_radii, mixed_loss, pair_indices
from src.baselines.rf import score
from src.data.acquire import digest, write_json
from src.data.preprocess import TRAIN, VALID, combine
from src.performance_v2.data import apply_normalizer, describe, fit_normalizer, load_development, validate_development
from src.performance_v2.physics import stress_matrices
from src.performance_v2.train import provenance as v2_provenance
from src.performance_v3.model import HybridCNN, build_model
from src.performance_v3.physics import limited_rotation, physical_view
from src.performance_v3.protocol import CONFIG, MODES, PREREGISTRATION_COMMIT, read_config, validate_request
from src.training.run import extract, predict


def provenance():
    result = v2_provenance()
    result['code_and_configs'].append(digest(CONFIG))
    result['preregistration_commit'] = PREREGISTRATION_COMMIT
    return result


def prepare(train, candidate, cfg):
    physical = physical_view(train.X, candidate['representation'], cfg)
    norm = fit_normalizer(physical[:, :3], train.metadata, 'axis_zscore')
    if physical.shape[1] > 3:
        norm['mean'] += [0.] * 7
        norm['scale'] += [1.] * 7
        norm['kind'] = 'source_motion_zscore_and_fixed_local_posture'
    return torch.from_numpy(apply_normalizer(physical, norm)), norm


def view(model, windows, candidate, norm, cfg):
    physical = physical_view(windows.X, candidate['representation'], cfg)
    return predict(model, torch.from_numpy(apply_normalizer(physical, norm)), cfg['batch_size'])


def load_sources():
    frozen = json.loads(Path('artifacts/performance_v2/dev/p0/p0_sources.json').read_text())
    data, manifests = {}, {}
    for d in ('uci_har', 'pamap2'):
        data[d], manifests[d] = load_development(d)
        if (manifests[d]['partitions'] != frozen['sources'][d]['partitions'] or
                manifests[d]['source_archive']['sha256'] != frozen['sources'][d]['source_archive']['sha256']):
            raise ValueError('V3 source data differ from frozen V2 five-class development protocol')
    return data, manifests


def train_one(mode, candidate, seed, cfg, output, data, *, smoke=False):
    validate_request(mode, candidate, seed, cfg, smoke=smoke)  # before data/checkpoint I/O
    if output.exists():
        raise FileExistsError('Existing V3 experiment preserved')
    if data is None:
        data, _ = load_sources()
    if set(data) != {'uci_har', 'pamap2'}:
        raise PermissionError('Independent target data unavailable to V3 training')
    for w in data.values():
        validate_development(w)
    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    epochs = 1 if smoke else cfg['epochs']
    training_datasets = MODES[mode]
    train = combine([data[d].take(np.flatnonzero(data[d].metadata.split.eq(TRAIN).to_numpy())) for d in training_datasets], 64)
    valid = {d: w.take(np.flatnonzero(w.metadata.split.eq(VALID).to_numpy())) for d, w in data.items()}
    clean, norm = prepare(train, candidate, cfg)
    y = torch.from_numpy(train.y)
    users = sorted(train.metadata.subject_id.unique())
    domain = torch.tensor([users.index(u) for u in train.metadata.subject_id], dtype=torch.long)
    model = build_model(candidate, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    order_rng = torch.Generator().manual_seed(seed)
    pair_rng = torch.Generator().manual_seed(seed+1000)
    mix_rng = np.random.default_rng(seed+2000)
    rotation_rng = torch.Generator().manual_seed(seed+3000)
    history, best, steps = [], None, 0
    radii = torch.ones(len(users), 5)
    method = candidate['method']
    start_train = perf_counter()
    for epoch in range(1, epochs+1):
        start = perf_counter()
        x = clean
        if candidate['augment']:
            raw, _ = limited_rotation(train.X, rotation_rng, cfg)
            x = torch.from_numpy(apply_normalizer(physical_view(raw, candidate['representation'], cfg), norm))
        model.eval()
        if method in SEMANTIC:
            radii = class_radii(extract(model, x, cfg['batch_size']), y, domain, domains=len(users), classes=5)
        model.train()
        losses, regularizers = [], []
        for anchors in torch.randperm(len(x), generator=order_rng).split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            partner = pair_indices(y, domain, anchors, generator=pair_rng)
            lam = float(mix_rng.beta(cfg['alpha'], cfg['alpha']))
            loss, _ = mixed_loss(model, x, y, domain, partner, anchors=anchors, lam=lam,
                                 radii=radii, method=method, gamma=cfg['gamma'], top_k=cfg['top_k'])
            if isinstance(model, HybridCNN):
                actual = x[anchors] if method=='erm' else lam*x[anchors]+(1-lam)*x[partner]
                regularizer = model.regularizer(actual)
                loss = loss + regularizer
                regularizers.append(float(regularizer.detach()))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite V3 source loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite V3 gradient')
            optimizer.step(); steps += 1
            losses.append(float(loss.detach()))
        model.eval()
        metrics = {d: score(valid[d].y, view(model, valid[d], candidate, norm, cfg), cfg['labels']) for d in training_datasets}
        criterion = float(np.mean([m['macro_f1'] for m in metrics.values()]))
        history.append({'epoch': epoch, 'mean_loss': float(np.mean(losses)),
                        'mean_pose_penalty': float(np.mean(regularizers)) if regularizers else 0.,
                        'source_selection': metrics, 'selection_macro_f1': criterion, 'elapsed_s': perf_counter()-start})
        if best is None or criterion > best['selection_macro_f1']:
            best = {'epoch': epoch, 'selection_macro_f1': criterion}
            torch.save({'model': model.state_dict(), 'config': cfg, 'candidate': candidate, 'seed': seed,
                        'mode': mode, 'smoke': smoke, 'best': best, 'normalization': norm}, output/'best.pt')
        write_json(output/'history.json', history)
        print(f'{mode} {candidate["id"]} seed={seed} epoch={epoch}/{epochs} source_F1={criterion:.6f}', flush=True)
    train_seconds = perf_counter()-start_train
    saved = torch.load(output/'best.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(saved['model']); model.eval()
    evaluations = {}
    for dataset, w in valid.items():
        pred = view(model, w, candidate, norm, cfg)
        stress = {}
        for name, matrix in stress_matrices().items():
            rotated = type(w)((matrix@w.X).astype(np.float32), w.y, w.metadata)
            rp = view(model, rotated, candidate, norm, cfg)
            stress[name] = {**score(w.y, rp, cfg['labels']), 'prediction_agreement_with_clean': float((rp==pred).mean())}
        ablations = {}
        if isinstance(model, HybridCNN):
            for ablation in cfg['model']['fusion_ablation']:
                model.ablation = ablation
                ablations[ablation] = score(w.y, view(model, w, candidate, norm, cfg), cfg['labels'])
            model.ablation = 'full'
        timing = []
        for _ in range(cfg['inference_repeats']):
            start=perf_counter(); view(model,w,candidate,norm,cfg); timing.append(perf_counter()-start)
        evaluations[dataset] = {
            'role': 'source_validation' if dataset in training_datasets else 'previously_seen_cross_library_development',
            'clean': score(w.y,pred,cfg['labels']), 'predicted_counts': np.bincount(pred,minlength=5).tolist(),
            'subjects': {u: score(w.y[w.metadata.subject_id.eq(u).to_numpy()], pred[w.metadata.subject_id.eq(u).to_numpy()], cfg['labels'])
                         for u in sorted(w.metadata.subject_id.unique())},
            'stress': stress, 'fusion_ablation': ablations,
            'batch_transform_inference_us_per_window': float(np.median(timing)/len(w.y)*1e6)}
    result = {'status':'PASS','scope':cfg['scope'],'started_utc':started,'holdout_status':'HOLDOUT_NOT_OPENED',
              'independent_holdout_accessed':False,'mode':mode,'training_datasets':training_datasets,
              'candidate':candidate,'seed':seed,'smoke':smoke,'config':cfg,'config_file':digest(CONFIG),
              'effective_config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
              'provenance':provenance(),'normalization':norm,'best':best,'history':history,'optimizer_steps':steps,
              'source_partitions':{d:describe(w) for d,w in data.items()},'validation':evaluations,
              'checkpoint':digest(output/'best.pt'),'resource':{'device':'cpu','threads':2,'parameters':sum(p.numel() for p in model.parameters()),
              'training_seconds':train_seconds,'checkpoint_bytes':(output/'best.pt').stat().st_size}}
    write_json(output/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); cfg=read_config()
    validate_request(args.mode,cfg['candidates'][0],7,cfg,smoke=args.smoke)
    if args.output.exists():
        raise FileExistsError('Existing run preserved; output directory must be new')
    data, manifests=load_sources()
    args.output.mkdir(parents=True)
    write_json(args.output/'source_manifest.json',manifests)
    for c in cfg['candidates']:
        for seed in ([7] if args.smoke else cfg['seeds']):
            out=args.output/c['id']/str(seed)
            try:
                train_one(args.mode,c,seed,cfg,out,data,smoke=args.smoke)
            except Exception as error:
                write_json(out/'failure.json',{'status':'FAILED','type':type(error).__name__,'error':str(error),
                                             'holdout_status':'HOLDOUT_NOT_OPENED'})
                raise
    write_json(args.output/'completed.json',{'status':'PASS','mode':args.mode,'smoke':args.smoke,'holdout_status':'HOLDOUT_NOT_OPENED'})


if __name__=='__main__':
    main()
