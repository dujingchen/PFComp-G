"""Replay short checkpoints and evaluate the frozen 200-step endpoint."""
import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'conditional_20261109'))
import real

ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'local_archive' / 'conditional_20261109'
BACKEND = Path('D:/newshiyan/research/carfgu_compensation_20261023')
SHARDS = dict(pokec_z='pokec', pokec_n='pokec', income='income_bail', bail='income_bail',
              credit='credit', sport='sport', occupation='occupation')
FRESH = ('pokec_z', 'pokec_n', 'income', 'occupation')


def measure_short(native, logits, fields):
    p = logits.softmax(dim=1)[:, 1]
    ids = fields['indices']['audit'].cpu().numpy()
    return dict(train_soft=float(real.common.gaps(p, real.common.group_indices(fields, 'train')).abs().sum()),
                audit=native.metric(logits, fields['y'], fields['s'], ids))


def support(fields, split):
    ids = fields['indices'][split]
    s, y = fields['s'][ids], fields['y'][ids]
    return min(int(((s == g) & (y == label)).sum()) for g in (0, 1) for label in (0, 1))


def gradient_diagnostics(model, fields):
    logits = model(fields['x'], fields['edge'])
    p = logits.softmax(dim=1)[:, 1]
    ids = fields['indices']['train']
    params = tuple(param for param in model.parameters() if param.requires_grad)
    fair = [real.common.gaps(p, real.common.group_indices(fields, split)).abs().sum() for split in ('train', 'audit')]
    g_train = torch.autograd.grad(fair[0], params, retain_graph=True)
    g_audit = torch.autograd.grad(fair[1], params, retain_graph=True)
    g_ce = torch.autograd.grad(F.cross_entropy(logits[ids], fields['y'][ids]), params)
    dot = sum(float((a * b).sum()) for a, b in zip(g_train, g_ce))
    norm2 = sum(float(a.square().sum()) for a in g_train)
    return dict(train_audit_cosine=real.common.vector_cosine(g_train, g_audit),
                fair_ce_cosine=real.common.vector_cosine(g_train, g_ce), fair_ce_dot=dot,
                first_order=0.5 * norm2 + dot)


def episode(native, core, context):
    common = real.common
    model, fields, error = common.compact(native, native.unlearn(context, 'GNNDelete'), context)
    real.add_audit(fields, context)
    with torch.no_grad():
        baseline = measure_short(native, model(fields['x'], fields['edge']), fields)
    features = gradient_diagnostics(model, fields)
    features['min_cell'] = {split: support(fields, split) for split in ('train', 'audit')}
    records = {}
    for name, weight in [('C', 0.5), ('StableCE', 0.0)]:
        candidate = copy.deepcopy(model)
        points, _ = core.fit(candidate, fields['x'], fields['edge'], fields['y'], fields['s'],
                             fields['indices']['train'], weight, (20, 50, 200), 0.1, 0.0001,
                             context['seed'] + 31571, lambda z: measure_short(native, z, fields), lr=0.001)
        records[name] = dict(short={str(row['epoch']): row for row in points},
                             test=real.measure(native, candidate, fields)['test'])
    records['U'] = dict(baseline=baseline, test=real.measure(native, model, fields)['test'])
    return dict(dataset=context['dataset'], seed=context['seed'], features=features, actions=records, compact_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['retro', 'fresh'], required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--datasets', nargs='+', choices=SHARDS)
    args = parser.parse_args()
    out = args.output.resolve()
    sys.path.insert(0, str(BACKEND))
    import native_backend as native
    import compensation_core as core

    torch.set_num_threads(4)
    datasets = args.datasets or (list(SHARDS) if args.phase == 'retro' else FRESH)
    if args.phase == 'fresh' and not set(datasets).issubset(FRESH):
        raise ValueError('Dataset outside frozen fresh cohort')
    seeds = range(36001, 36017) if args.phase == 'retro' else range(36501, 36507)
    staged = ROOT / 'local_archive' / 'applicability_20261109' / 'gpu_credit' / 'staged_data'
    paths = {name: (ARCHIVE / 'external_data' if name in ('sport', 'occupation') else staged) / f'{name}.npz'
             for name in datasets}
    files = [HERE / 'protocol.md', Path(__file__), Path(real.__file__), Path(core.__file__), Path(native.__file__)]
    manifest = dict(phase=args.phase, seeds=list(seeds), datasets=list(datasets),
                    data_sha256={name: real.common.sha(path) for name, path in paths.items()},
                    source_sha256={path.name: real.common.sha(path) for path in files},
                    gpu=torch.cuda.get_device_name(0))
    manifest_path = out / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Run manifest mismatch')
    real.common.write_json(manifest_path, manifest)
    for name, path in paths.items():
        data = real.common.load_npz(path)
        for seed in seeds:
            result = out / 'episodes' / name / f'{seed}.json'
            if result.exists():
                continue
            source = out if args.phase == 'fresh' else ARCHIVE / f'real_{SHARDS[name]}'
            if args.phase == 'retro':
                folder = source / 'models' / name / f'seed_{seed}'
                if not all((folder / f).is_file() for f in ('original.pt', 'original.json', 'GNNDelete.pt')):
                    raise FileNotFoundError(f'Missing archived checkpoint: {folder}')
            context = real.prepare(native, core, data, name, seed, source)
            real.common.write_json(result, episode(native, core, context))
            print(f'DONE {name} {seed}', flush=True)


if __name__ == '__main__':
    main()
