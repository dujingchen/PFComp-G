"""Analyze the frozen COMPAS and Twitch follow-up for PFComp-G."""

import argparse
from collections import Counter
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


GRAPHS = ('compas', 'twitch')
SEEDS = range(37201, 37217)
CONTROLS = ('U', 'StableCE')
SIMPLE_AND_FULL = ('Full', 'Simple')
METRICS = ('sp', 'eo', 'bacc')
MARGINS = {'sp': 0.0, 'eo': 0.0, 'fair': 0.005, 'bacc': -0.01}
MATCH_TOLERANCE = 0.005
MIN_ELIGIBLE = 12
ALPHA = 0.05
EPSILON = 1e-12


def numeric(value, field, low=0.0, high=1.0):
    if type(value) not in (float, int) or not isfinite(value) or not low <= value <= high:
        raise ValueError(f'Invalid {field}: {value!r}')
    return value


def minimum_support(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        value = min(value)
    if type(value) is not int or value < 0:
        raise ValueError(f'Invalid group support: {value!r}')
    return value


def validate_candidate(candidate, label, tuned):
    for split in ('audit', 'test'):
        scores = candidate[split]
        for metric in METRICS:
            numeric(scores[metric], f'{label}/{split}/{metric}')
        if 'positive_rate' in scores:
            numeric(scores['positive_rate'], f'{label}/{split}/positive_rate')
    numeric(candidate['l1'], f'{label}/l1', high=2.0)
    if tuned:
        numeric(candidate['weight'], f'{label}/weight', high=float('inf'))


def validate_row(row, path):
    for field in ('eligible', 'short20'):
        if type(row[field]) is not bool:
            raise ValueError(f'{path}: {field} must be Boolean')
    for split in ('train', 'audit'):
        minimum_support(row['support'][split])
    for field, names in (('actions', (*CONTROLS, 'C')), ('tuned', SIMPLE_AND_FULL), ('matched', SIMPLE_AND_FULL)):
        group = row[field]
        if field == 'matched' and group is None:
            continue
        for name in names:
            validate_candidate(group[name], f'{path}:{field}/{name}', tuned=field != 'actions')


def read_complete(root):
    expected = {(graph, seed) for graph in GRAPHS for seed in SEEDS}
    episodes = {}
    for path in sorted((root / 'episodes').glob('*/*.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        graph, seed = row['dataset'], row['seed']
        key = (graph, seed)
        if (path.parent.name, path.stem) != (graph, str(seed)):
            raise ValueError(f'Graph or seed does not match file path: {path}')
        if key in episodes:
            raise ValueError(f'Duplicate episode: {key}')
        validate_row(row, path)
        episodes[key] = row
    if episodes.keys() != expected:
        raise ValueError(f'Incomplete cohort. Missing={sorted(expected - episodes.keys())}, '
                         f'extra={sorted(episodes.keys() - expected)}')
    return episodes


def change(candidate, reference):
    sp = reference['sp'] - candidate['sp']
    eo = reference['eo'] - candidate['eo']
    return {'sp': sp, 'eo': eo, 'fair': (sp + eo) / 2, 'bacc': candidate['bacc'] - reference['bacc']}


def passes(candidate, reference):
    effects = change(candidate, reference)
    return all(effects[metric] >= margin - EPSILON for metric, margin in MARGINS.items())


def passes_both(candidate, actions):
    return all(passes(candidate['test'], actions[control]['test']) for control in CONTROLS)


def estimate(values, margin=None):
    n = len(values)
    result = {'n': n, 'mean': mean(values) if n else None, 'ci95': None}
    if margin is not None:
        result.update(margin=margin, p_above=None)
    if n < 2:
        return result
    center = result['mean']
    se = stdev(values) / sqrt(n)
    if se <= EPSILON:
        # A zero empirical variance does not support a unique t test.
        return result
    half = float(t.ppf(0.975, n - 1)) * se
    result['ci95'] = [center - half, center + half]
    if margin is not None:
        result['p_above'] = float(t.sf((center - margin) / se, n - 1))
    return result


def fixed_summary(rows, infer=False):
    candidates = [row['actions'] for row in rows]
    comparisons = {}
    for control in CONTROLS:
        changes = [change(actions['C']['test'], actions[control]['test']) for actions in candidates]
        comparisons[control] = {
            metric: estimate([effects[metric] for effects in changes], margin if infer else None)
            for metric, margin in MARGINS.items()
        }
    success_by_action = {name: sum(passes(actions[name]['test'], actions['U']['test']) for actions in candidates)
                         for name in ('C', 'StableCE')}
    return {'n': len(rows), 'comparisons': comparisons, 'success_vs_U': success_by_action,
            'success_vs_StableCE': sum(passes(actions['C']['test'], actions['StableCE']['test'])
                                       for actions in candidates),
            'success_vs_both': sum(passes_both(actions['C'], actions) for actions in candidates),
            'fixed_minus_control_l1': {
                control: estimate([actions['C']['l1'] - actions[control]['l1'] for actions in candidates])
                for control in CONTROLS
            },
            'baseline_test': baseline_summary(rows, 'test')}


def baseline_summary(rows, split):
    values = [row['actions']['U'][split] for row in rows]
    output = {metric: estimate([scores[metric] for scores in values]) for metric in METRICS}
    output['fair'] = estimate([(scores['sp'] + scores['eo']) / 2 for scores in values])
    rate = [scores['positive_rate'] for scores in values if 'positive_rate' in scores]
    output['positive_rate'] = estimate(rate)
    output['constant_predictions'] = sum(
        bool(scores.get('constant_prediction', scores.get('positive_rate') in (0.0, 1.0))) for scores in values
    )
    return output


def confusion(rows):
    counts = dict.fromkeys(('tp', 'fp', 'fn', 'tn'), 0)
    for row in rows:
        test_pass = passes_both(row['actions']['C'], row['actions'])
        key = ('tp' if test_pass else 'fp') if row['short20'] else ('fn' if test_pass else 'tn')
        counts[key] += 1
    selected = counts['tp'] + counts['fp']
    positives = counts['tp'] + counts['fn']
    reasons = Counter(row.get('short_status', 'pass' if row['short20'] else 'not_passed') for row in rows)
    return dict(n=len(rows), **counts, precision=counts['tp'] / selected if selected else None,
                recall=counts['tp'] / positives if positives else None, reasons=dict(reasons))


def matches(pair, split):
    return all(abs(pair['Full'][split][metric] - pair['Simple'][split][metric]) <= MATCH_TOLERANCE + EPSILON
               for metric in METRICS)


def pair_summary(rows, field):
    selected = [(row[field], row['actions']) for row in rows if row[field] is not None]
    deltas = [change(pair['Full']['test'], pair['Simple']['test']) for pair, _ in selected]
    l1_delta = [pair['Full']['l1'] - pair['Simple']['l1'] for pair, _ in selected]
    weight_counts = {name: dict(Counter(str(pair[name]['weight']) for pair, _ in selected))
                     for name in SIMPLE_AND_FULL}
    test_match = [matches(pair, 'test') for pair, _ in selected]
    test_success = {name: [passes_both(pair[name], actions) for pair, actions in selected]
                    for name in SIMPLE_AND_FULL}
    full_and_simple_gain = [all(passes(pair[name]['test'], actions['U']['test']) for name in SIMPLE_AND_FULL)
                            for pair, actions in selected]
    both_methods_vs_both_controls = [a and b for a, b in zip(test_success['Full'], test_success['Simple'])]
    summary = {'n': len(selected), 'available': len(rows), 'weights': weight_counts,
               'audit_match': sum(matches(pair, 'audit') for pair, _ in selected),
               'test_match': sum(test_match), 'test_both_gain_vs_U': sum(full_and_simple_gain),
               'test_match_and_both_gain_vs_U': sum(match and gain for match, gain in zip(test_match, full_and_simple_gain)),
               'test_success_vs_both_controls': {name: sum(success) for name, success in test_success.items()},
               'test_both_methods_vs_both_controls': sum(both_methods_vs_both_controls),
               'test_match_and_both_methods_vs_both_controls': sum(
                   match and gain for match, gain in zip(test_match, both_methods_vs_both_controls)
               ),
               'test_delta': {key: estimate([delta[key] for delta in deltas]) for key in MARGINS},
               'full_minus_simple_l1': estimate(l1_delta), 'full_lower_l1': sum(delta < -EPSILON for delta in l1_delta),
               'full_higher_l1': sum(delta > EPSILON for delta in l1_delta)}
    for name in SIMPLE_AND_FULL:
        summary[f'{name}_l1'] = estimate([pair[name]['l1'] for pair, _ in selected])
        summary[f'{name}_minus_U_l1'] = estimate([pair[name]['l1'] - actions['U']['l1'] for pair, actions in selected])
    summary['test_matched_and_both_gain_full_minus_simple_l1'] = estimate([
        delta for delta, match, gain in zip(l1_delta, test_match, both_methods_vs_both_controls) if match and gain
    ])
    return summary


def holm_pair(claims):
    ceiling = 0.0
    for rank, claim in enumerate(sorted(claims.values(), key=lambda item: item['p_iut'])):
        ceiling = max(ceiling, min(1.0, claim['p_iut'] * (len(claims) - rank)))
        claim['p_holm'] = ceiling
        claim['joint_benefit_confirmed'] = claim['applicable'] and ceiling <= ALPHA


def analyze(episodes):
    output, claims = {}, {}
    for graph in GRAPHS:
        rows = [episodes[graph, seed] for seed in SEEDS]
        eligible = [row for row in rows if row['eligible']]
        fixed_eligible = fixed_summary(eligible, infer=True)
        tests = [effect['p_above'] for control in fixed_eligible['comparisons'].values() for effect in control.values()]
        applicable = len(eligible) >= MIN_ELIGIBLE and all(p_value is not None for p_value in tests)
        claims[graph] = {'eligible_n': len(eligible), 'applicable': applicable,
                         'p_iut': max(tests) if applicable else 1.0,
                         'reason': ('minimum_eligible_runs' if len(eligible) < MIN_ELIGIBLE else
                                    'unavailable_component_variance' if not applicable else None)}
        output[graph] = {
            'n': len(rows), 'eligible_n': len(eligible),
            'eligible_seeds': [row['seed'] for row in eligible],
            'support_min': {split: min(minimum_support(row['support'][split]) for row in rows)
                            for split in ('train', 'audit')},
            'audit_baseline_all': baseline_summary(rows, 'audit'),
            'audit_baseline_eligible': baseline_summary(eligible, 'audit'),
            'screen_all': confusion(rows), 'screen_eligible': confusion(eligible),
            'fixed_all': fixed_summary(rows), 'fixed_eligible': fixed_eligible,
            'tuned_all': pair_summary(rows, 'tuned'), 'tuned_eligible': pair_summary(eligible, 'tuned'),
            'matched_all': pair_summary(rows, 'matched'), 'matched_eligible': pair_summary(eligible, 'matched'),
        }
    holm_pair(claims)
    return {'complete': True, 'cohort_n': len(episodes), 'graphs': output, 'claims': claims,
            'protocol': {'graphs': list(GRAPHS), 'seeds': list(SEEDS), 'margins': MARGINS,
                         'minimum_eligible_runs': MIN_ELIGIBLE, 'match_tolerance': MATCH_TOLERANCE,
                         'alpha': ALPHA, 'holm_family_size': len(GRAPHS)}}


def display(effect, scale=100, places=2):
    if effect['mean'] is None:
        return '—'
    center = f"{scale * effect['mean']:+.{places}f}"
    if effect['ci95'] is None:
        return center
    low, high = effect['ci95']
    return f'{center} [{scale * low:+.{places}f}, {scale * high:+.{places}f}]'


def render(summary):
    lines = ["# COMPAS 与 Twitch 新图复核", "",
             "每图16个固定种子。公平收益为对照减候选，BAcc 变化为候选减对照，均为百分点。"
             "括号内是未校正的95%配对 t 区间。相对 U 和 StableCE 分别要求 SP 与 EOpp 收益大于零，"
             "平均公平收益大于0.5个百分点，且 BAcc 下降小于1个百分点。正向检验取必要条件中最大的单侧 p 值，"
             "两张图的合格子集主张统一作 Holm 校正。", "",
             "| 图 | 审查合格 | 全部逐次同时达标 | 合格逐次同时达标 | 20步 TP/FP/FN/TN（全部） | Holm p | 确认联合收益 |",
             "|---|---:|---:|---:|---|---:|---|"]
    for graph, result in summary['graphs'].items():
        claim = summary['claims'][graph]
        conf = '/'.join(str(result['screen_all'][key]) for key in ('tp', 'fp', 'fn', 'tn'))
        p_value = f"{claim['p_holm']:.3g}" if claim['applicable'] else '不适用'
        verdict = '是' if claim['joint_benefit_confirmed'] else '证据不足'
        all_pass = result['fixed_all']['success_vs_both']
        eligible_pass = result['fixed_eligible']['success_vs_both']
        lines.append(f"| {graph} | {result['eligible_n']}/{result['n']} | {all_pass}/{result['n']} | "
                     f"{eligible_pass}/{result['eligible_n']} | {conf} | {p_value} | {verdict} |")
    lines.extend(["", "| 图 | 分析集 | 对照 | SP 收益 | EOpp 收益 | 平均公平收益 | BAcc 变化 |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for graph, result in summary['graphs'].items():
        for field, name in (('fixed_all', '全部'), ('fixed_eligible', '审查合格')):
            for control, effects in result[field]['comparisons'].items():
                values = ' | '.join(display(effects[key]) for key in MARGINS)
                lines.append(f'| {graph} | {name} | {control} | {values} |')
    lines.extend(["", "## 审查集选择的完整与简化候选", "",
                  "| 图 | 选择方式 | 配对覆盖 | 完整／简化各自达标 | 测试仍匹配 | 测试仍匹配且两候选均胜两参照 | 完整减简化 $L_1$ |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for graph, result in summary['graphs'].items():
        for field, name in (('tuned_all', '分别选权重'), ('matched_all', '审查集配对')):
            pair = result[field]
            successes = pair['test_success_vs_both_controls']
            lines.append(f"| {graph} | {name} | {pair['n']}/{pair['available']} | "
                         f"{successes['Full']}／{successes['Simple']} | {pair['test_match']}/{pair['n']} | "
                         f"{pair['test_match_and_both_methods_vs_both_controls']}/{pair['n']} | "
                         f"{display(pair['full_minus_simple_l1'], scale=1, places=4)} |")
    lines.extend(["", "测试匹配要求 SP、EOpp 和 BAcc 分别相差至多0.5个百分点。$L_1$ 是相对同一普通保留重训模型的预测概率距离。"
                  "结果衡量固定图上的种子波动。", ""])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    summary = analyze(read_complete(args.root))
    report = render(summary)
    outputs = {'summary.json': json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), 'report.md': report}
    for name, content in outputs.items():
        path = args.root / name
        pending = path.with_suffix('.tmp')
        pending.write_text(content, encoding='utf-8')
        pending.replace(path)
    print(f"Analyzed {summary['cohort_n']} planned episodes from {args.root}")


if __name__ == '__main__':
    main()
