"""Restore grouped comparison columns, EOdds and objective best-value emphasis."""
from pathlib import Path
import csv
import json
import shutil
import statistics
import zipfile

root = Path('D:/PFComp-G')
tex = root / '论文LaTeX'
data = root / 'local_archive/routes_cost_20261123'
backup = root / 'local_archive/table_layout_restore_20261123'
backup.mkdir(exist_ok=True)
for source in [tex / 'main.tex', data / 'summary.csv', data / 'analysis.json']:
    if not (backup / source.name).exists():
        shutil.copy2(source, backup / source.name)

# EOdds was already recorded for every original route, but was omitted from
# the previous summary projection. No model rerun or historical metric merge.
raw = [r for file in (data / 'episodes').glob('*/*.json')
       for r in json.loads(file.read_text(encoding='utf8'))]
assert len(raw) == 360
for r in raw:
    assert abs(r['eod'] - max(r['eo'], r['fpr_gap'])) < 1e-12
with (data / 'summary.csv').open(encoding='utf-8-sig', newline='') as f:
    summary = list(csv.DictReader(f))
for row in summary:
    values = [r['eod'] for r in raw if (r['dataset'], r['method']) ==
              (row['dataset'], row['method'])]
    assert len(values) == 20
    row['eod_mean'] = statistics.mean(values)
    row['eod_seed_sd'] = statistics.stdev(values)
with (data / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
analysis = json.loads((data / 'analysis.json').read_text(encoding='utf8'))
by_key = {(r['dataset'], r['method']): r for r in summary}
for r in analysis['results']:
    s = by_key[r['dataset'], r['method']]
    r.update(eod_mean=s['eod_mean'], eod_seed_sd=s['eod_seed_sd'])
(data / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding='utf8')

order = ['FIM+PFComp-G', 'GNNDelete+PFComp-G', 'FIM', 'GNNDelete', 'FairGU', 'FGU-R']
names = {'FIM+PFComp-G': 'PFComp-G（FIM）',
         'GNNDelete+PFComp-G': 'PFComp-G（GNNDelete）',
         'FIM': 'FIM（仅遗忘）', 'GNNDelete': 'GNNDelete（仅遗忘）',
         'FairGU': 'FairGU', 'FGU-R': 'FGU-R（参数聚合）'}
metrics = ['bacc', 'sp', 'eo', 'eod', 'deployed_update_s']
lines = []
bold_count = 0
for index, (dataset, title) in enumerate([('pokec_z', 'Pokec-z'),
                                         ('pokec_n', 'Pokec-n'), ('income', 'Income')]):
    if index:
        lines.append(r'\midrule')
    best = {metric: (max if metric == 'bacc' else min)(
        float(by_key[dataset, method][metric + '_mean']) for method in order)
        for metric in metrics}
    for j, method in enumerate(order):
        row = by_key[dataset, method]
        cells = []
        for metric in metrics:
            scale = 1 if metric == 'deployed_update_s' else 100
            digits = 2
            mean = float(row[metric + '_mean'])
            sd = float(row[metric + '_seed_sd'])
            cell = f'{mean * scale:.{digits}f}\\pm{sd * scale:.{digits}f}'
            if abs(mean - best[metric]) < 1e-12:
                cell = r'\boldsymbol{' + cell + '}'
                bold_count += 1
            cells.append('$' + cell + '$')
        prefix = rf'\multirow{{6}}{{*}}{{{title}}}' if j == 0 else ''
        lines.append(prefix + ' & ' + names[method] + ' & ' + ' & '.join(cells) + r'\\')
assert bold_count == 15
table = r'''\begin{table}[!htbp]
\centering\fontsize{6.7}{8.4}\selectfont
\setlength{\tabcolsep}{1.5pt}\renewcommand{\arraystretch}{1.12}
\caption{六路线的公平、效用与部署后更新成本。同批重跑使用三个固定图、1\%随机训练节点删除及20个配对种子（23001--23020）；报告均值$\pm$样本标准差。BAcc及三个公平差距单位\%，时间单位秒。粗体为同一数据集各列最优均值对应单元格（包括仅遗忘参照），不表示统计显著性。$T_{\rm post}$为遗忘与200步补偿之和，包含相应验证及发布保存，不含初次训练。方法结构与训练预算不同，FGU-R为独立重实现。}\label{tab:strong}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
\multirow{2}{*}{数据集} & \multirow{2}{*}{方法} & 预测效用 & \multicolumn{3}{c}{群体公平差距} & 更新成本\\
\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(l){7-7}
 & & BAcc $\uparrow$ & SP $\downarrow$ & EOpp $\downarrow$ & EOdds $\downarrow$ & $T_{\rm post}$ $\downarrow$\\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}
\end{table}'''
main_path = tex / 'main.tex'
main = main_path.read_text(encoding='utf8')
label = main.index(r'\label{tab:strong}')
start = main.rfind(r'\begin{table}', 0, label)
end = main.index(r'\end{table}', label) + len(r'\end{table}')
main = main[:start] + table + main[end:]
main = main.replace('原10种子比较及EOdds、阈值结果保留在', '原10种子比较及阈值结果保留在')
main_path.write_text(main, encoding='utf8')

supp_path = tex / 'supplement_sections/s2_results.tex'
supp = supp_path.read_text(encoding='utf8')
supp = supp.replace('全部路线的BAcc、SP和EOpp均从同批最终输出计算',
                    '全部路线的BAcc、SP、EOpp和EOdds均从同批最终输出计算')
supp_path.write_text(supp, encoding='utf8')
bundle = tex / 'supplement_data/routes_cost_20261123'
shutil.copy2(data / 'summary.csv', bundle / 'summary.csv')
readme = bundle / 'README.txt'
text = readme.read_text(encoding='utf8')
text += '\nEOdds (eod) = max(EOpp gap, FPR gap), computed per seed before aggregation.\nAll 360 original route records already contain eod; its summary was restored\nwithout rerunning models or combining old ten-seed metrics with new timing.\n'
readme.write_text(text, encoding='utf8')
with zipfile.ZipFile(tex / 'supplement_data.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for file in sorted((tex / 'supplement_data').rglob('*')):
        if file.is_file():
            archive.write(file, file.relative_to(tex))
print('Restored grouped headers, full method names, EOdds and all 15 column-best cells.')
print('EOdds verified from all 360 original per-seed records; no experiment rerun.')
