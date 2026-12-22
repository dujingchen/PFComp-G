"""Run held-out-seed tests of frozen PFComp-G configurations on real graphs."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'real_protocol.json'
P = json.loads(PROTOCOL.read_text(encoding='utf-8'))
sys.path.insert(0, str(HERE.parent / 'applicability_20261109'))
import run as common


def prepare(native, core, data, dataset, seed, output):
    folder = output / 'models' / dataset / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    split = native.split(data, seed)
    rng = np.random.default_rng(seed + 771)
    count = max(1, round(P['deletion_ratio'] * len(split['train'])))
    deleted = np.sort(rng.choice(split['train'], count, replace=False))
    retained = np.setdiff1d(split['train'], deleted)
    device = torch.device('cuda')
    edge = torch.as_tensor(np.stack([data['row'], data['col']]), device=device)
    ids = torch.as_tensor(deleted, device=device)
    removed = torch.isin(edge[0], ids) | torch.isin(edge[1], ids)
    args = copy.deepcopy(native.DEFAULTS)
    args.update(dataset_name=dataset, base_model='GCN', downstream_task='node', hidden_dim=64,
                out_dim=2, cuda=0, unlearning_epochs=P['unlearn_epochs'], test_freq=10, num_runs=1,
                num_epochs=P['train_epochs'], checkpoint_dir=str(folder / 'gnndelete_native'),
                unlearning_model='gnndelete_nodeemb')
    context = dict(sp=split, deleted=deleted, retain=retained,
                   x=torch.as_tensor(data['x'], device=device),
                   y=torch.as_tensor(data['y'], device=device).long(),
                   s=torch.as_tensor(data['s'], device=device).long(), edge=edge,
                   redge=edge[:, ~removed], df=removed, args=args, folder=folder,
                   dataset=dataset, seed=seed, ratio=P['deletion_ratio'], request='random')
    core.seed_all(seed)
    original = native.GCNNet(args, data['x'].shape[1], 2).to(device)
    native.fit_base(original, context, split['train'], folder / 'original.pt', seed, P['train_epochs'])
    context['original'] = original
    return context


def add_audit(fields, context):
    kept = np.setdiff1d(np.arange(len(context['y'])), context['deleted'])
    original = context['sp']['audit']
    compact = np.searchsorted(kept, original)
    assert np.array_equal(kept[compact], original)
    fields['indices']['audit'] = torch.as_tensor(compact, device=fields['x'].device)


@torch.no_grad()
def measure(native, model, fields):
    model.eval()
    logits = model(fields['x'], fields['edge'])
    probability = logits.softmax(dim=1)[:, 1]
    values = {}
    for split, indices in fields['indices'].items():
        values[f'{split}_soft'] = float(common.gaps(probability, common.group_indices(fields, split)).abs().sum())
        if split != 'train':
            values[split] = native.metric(logits, fields['y'], fields['s'], indices.cpu().numpy())
    return values


def diagnose(unlearned, fields, baseline):
    # Pre-compensation predictors deliberately exclude frozen-test labels and metrics.
    unlearned.eval()
    scores = unlearned(fields['x'], fields['edge']).softmax(dim=1)[:, 1]
    params = tuple(param for param in unlearned.parameters() if param.requires_grad)
    gaps = {split: common.gaps(scores, common.group_indices(fields, split))
            for split in ('train', 'val', 'audit')}
    grads = {split: torch.autograd.grad(gap.abs().sum(), params, retain_graph=True)
             for split, gap in gaps.items()}
    angles = {split: common.vector_cosine(grads['train'], grads[split]) for split in ('val', 'audit')}
    aligned = all(bool((gaps['train'] * gaps[split] > 0).all()) for split in ('val', 'audit'))
    cells = {}
    for split in ('val', 'audit'):
        ids = fields['indices'][split]
        s, y = fields['s'][ids], fields['y'][ids]
        cells[split] = min(int(((s == group) & (y == label)).sum()) for group in (0, 1) for label in (0, 1))
    initial = {split: (baseline[split]['sp'] + baseline[split]['eo']) / 2 for split in ('val', 'audit')}
    return dict(adequate_support=min(cells.values()) >= P['min_group_label_cell'],
                min_group_label_cells=cells, gradient_aligned=min(angles.values()) > 0,
                gradient_cosines=angles, signed_aligned=aligned, baseline_hard_gaps=initial,
                headroom=min(initial.values()) >= P['headroom'])


def run_episode(native, core, context):
    model, fields, compact_error = common.compact(native, native.unlearn(context, 'GNNDelete'), context)
    add_audit(fields, context)
    actions = {'U': measure(native, model, fields)}
    features = diagnose(model, fields, actions['U'])
    for recipe, weight in P['fairness_weights'].items():
        candidate = copy.deepcopy(model)
        core.fit(candidate, fields['x'], fields['edge'], fields['y'], fields['s'], fields['indices']['train'],
                 weight, (P['update_steps'],), P['distillation'], P['proximal_weight'],
                 context['seed'] + 31571, lambda _: {}, lr=P['learning_rate'])
        actions[recipe] = measure(native, candidate, fields)
    return dict(dataset=context['dataset'], seed=context['seed'], features=features, actions=actions,
                compact_max_error=compact_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--external-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=P['datasets'], required=True)
    args = parser.parse_args()
    archive, source, external, output = (p.resolve() for p in (args.archive, args.data, args.external_data, args.output))
    sys.path.insert(0, str(archive / 'research/carfgu_compensation_20261023'))
    import native_backend as native
    import compensation_core as core

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    sources = {name: (external if name in P['new_graphs'] else source) / f'{name}.npz' for name in args.datasets}
    manifest = dict(protocol=P, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                    input_sha256={name: common.sha(path) for name, path in sources.items()},
                    code_sha256={str(path): common.sha(path) for path in [PROTOCOL, Path(__file__),
                                 Path(common.__file__), Path(core.__file__), Path(native.__file__)]})
    manifest_file = output / 'manifest.json'
    if manifest_file.exists():
        if json.loads(manifest_file.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Different input/protocol; use a fresh output directory')
    else:
        common.write_json(manifest_file, manifest)

    for name, path in sources.items():
        data = common.load_npz(path)
        print(f'GRAPH {name} {common.describe(data)}', flush=True)
        for seed in P['seeds']:
            result_file = output / 'episodes' / name / f'{seed}.json'
            if result_file.exists():
                continue
            print(f'START {name} {seed}', flush=True)
            start = time.perf_counter()
            context = prepare(native, core, data, name, seed, output)
            result = run_episode(native, core, context)
            common.write_json(result_file, result)
            del context
            torch.cuda.empty_cache()
            print(f'DONE {name} {seed} {time.perf_counter() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
