"""Matched stability ablation on the archived compact-graph cohort."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get('PFCOMP_ARCHIVE', HERE.parents[1]))
ARCHIVE_HELPERS = ARCHIVE/'research'/'replication_20261024'/'revision_20261025_analysis'/'gradient_probe'
BACKENDS = ('FIM', 'GNNDelete')
DATASETS = ('pokec_z', 'pokec_n', 'income')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    pending.replace(path)


@torch.no_grad()
def predict(model, q):
    model.eval()
    return model(q['x'], q['edge'])


def fit(core, model, q, recipe, seed, full):
    candidate = copy.deepcopy(model)
    info, _ = core.fit(candidate, q['x'], q['edge'], q['y'], q['s'], q['retain'], recipe['weight'],
                       (recipe['epoch'],), recipe.get('distill', .1) if full else 0.,
                       recipe.get('prox', .0001) if full else 0., seed + 31571, lambda _: {}, lr=recipe['lr'])
    return candidate.eval(), info[-1]['seconds']


@torch.no_grad()
def distance(logits, reference, indices):
    a = logits[indices].softmax(1)
    b = reference[indices].softmax(1)
    return dict(l1=float((a-b).abs().sum(1).mean()),
                kl=float((b * (b.clamp_min(1e-12).log() - a.clamp_min(1e-12).log())).sum(1).mean()))


def extract(attack, original_graph, start, candidate, context, ids):
    model = copy.deepcopy(start)
    model.load_state_dict(candidate.state_dict())
    if hasattr(model, 'deletion1'):
        for name in ('deletion1', 'deletion2'):
            layer = getattr(model, name)
            layer.mask[context['deleted']] = False
    return attack.feature(model, original_graph, ids)


def run_dataset(g, attack, dataset, out):
    for seed in g.P['seeds']:
        directory = out / dataset / str(seed)
        if (directory/'complete.json').is_file() and (directory/'features.npz').is_file():
            continue
        context, q = g.load_context(dataset, seed)
        idx = q['splits']['frozen_test']
        raw = context['raw']
        sp = context['sp']
        attack_ids = np.sort(np.concatenate([sp[k] for k in ('train', 'val', 'audit')]))
        features = dict(ids=attack_ids)
        for label,path in [('deleted', ('deleted', 'audit', 521, None)),
                           ('retained', ('retain', 'audit', 789, 500)),
                           ('shadow_deleted', ('deleted', 'val', 1521, None)),
                           ('shadow_retained', ('retain', 'val', 2789, 500))]:
            source, pool, offset, limit = path
            features[label] = np.array(attack.match(context[source], sp[pool], context, seed+offset, limit))
        retrain = g.n.GCNNet(context['args'], raw['x'].shape[1], 2).cuda().eval()
        retrain.load_state_dict(torch.load(context['folder']/'retrain.pt', map_location='cuda', weights_only=True))
        rows = []
        for backend in BACKENDS:
            model = g.load_model(context, backend)
            original_mask_model = g.load_model(context, backend, compact=False)
            original_probs = g.REP/dataset/f'seed_{seed}'/backend/'predictions.npz'
            u_logits = predict(model, q)
            r_logits = predict(retrain, q)
            with np.load(original_probs) as cached:
                for name, values in [('U', u_logits), ('R', r_logits)]:
                    saved = cached[name]
                    assert saved.shape == tuple(values.shape)
                    assert float(np.max(np.abs(saved - values.cpu().numpy()))) <= 1e-4, (dataset, seed, backend, name)
                assert np.array_equal(cached['test_idx'], idx)
                assert np.array_equal(cached['retained_original_ids'], context['keep'])
            recipe = g.P['recipes'][dataset][backend]
            candidates = {'U': model, 'R': retrain}
            times = dict(U=0., R=0.)
            for name in ('Full', 'Simple'):
                candidates[name], times[name] = fit(g.core, model, q, recipe, seed, name == 'Full')
                rname = 'R' + name
                candidates[rname], times[rname] = fit(g.core, retrain, q, recipe, seed, name == 'Full')
            logits = {name: predict(m, q) for name, m in candidates.items()}
            for name, z in logits.items():
                result = g.n.metric(z, q['y'], q['s'], idx)
                result.update({f'R_{k}': v for k,v in distance(z, r_logits, idx).items()})
                if name in ('Full', 'Simple'):
                    result.update({f'matched_{k}': v for k,v in distance(z, logits['R'+name], idx).items()})
                rows.append(dict(dataset=dataset, backend=backend, seed=seed, state=name, seconds=times[name], **result))
                features[f'{backend}_{name}'] = extract(attack, context,
                                                        retrain if name.startswith('R') else original_mask_model,
                                                        candidates[name], context, attack_ids)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory/'features.npz', **features)
        write_json(directory/'complete.json', rows)
        print(f'DONE {dataset} {seed}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True, choices=DATASETS)
    args = parser.parse_args()
    out = args.output.resolve()
    sys.path.insert(0, str(ARCHIVE_HELPERS))
    import run_gradient_probe as g
    import run_compact_attack as attack

    manifest_files = [Path(__file__), HERE/'protocol.md', Path(g.__file__), Path(attack.__file__),
                      Path(g.core.__file__), Path(g.n.__file__), g.PROJECT/'experiments'/'preregistered_protocol.json']
    manifest = dict(source_sha256={p.name: g.digest(p) for p in manifest_files},
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0), seeds=g.P['seeds'])
    if (out/'manifest.json').exists() and manifest != json.loads((out/'manifest.json').read_text(encoding='utf-8')):
        raise ValueError('Manifest differs from existing run')
    write_json(out/'manifest.json', manifest)
    torch.set_num_threads(4)
    for ds in args.datasets:
        run_dataset(g, attack, ds, out)


if __name__ == '__main__':
    main()
