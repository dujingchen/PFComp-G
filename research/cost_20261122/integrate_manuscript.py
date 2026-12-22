"""Integrate the complete six-route study without mixing evaluation cohorts."""
from pathlib import Path
import csv
import json
import shutil
import zipfile
from datetime import datetime

BASE = Path('D:/PFComp-G')
TEX = BASE / '论文LaTeX'
DATA = BASE / 'local_archive/routes_cost_20261123'
BACKUP = BASE / 'local_archive/manuscript_cost_integration_20261123'
BACKUP.mkdir(exist_ok=True)
paths = ['main.tex', 'supplement_sections/s1_implementation.tex',
         'supplement_sections/s2_results.tex', '使用说明.md']
for rel in paths:
    target = BACKUP / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(TEX / rel, target)

with (DATA / 'summary.csv').open(encoding='utf-8-sig', newline='') as f:
    summary = list(csv.DictReader(f))
lookup = {(r['dataset'], r['method']): r for r in summary}
assert len(lookup) == 18 and all(int(r['seeds']) == 20 for r in summary)
comparisons = json.loads((DATA / 'paired_comparisons.json').read_text(encoding='utf8'))
assert comparisons['complete'] and comparisons['roster_verified']
datasets = [('pokec_z', 'Pokec-z'), ('pokec_n', 'Pokec-n'), ('income', 'Income')]
methods = ['FIM', 'FIM+PFComp-G', 'GNNDelete', 'GNNDelete+PFComp-G', 'FairGU', 'FGU-R']
names = {'FIM+PFComp-G': r'FIM+$C$', 'GNNDelete+PFComp-G': r'GNNDelete+$C$'}

def fmt(r, metric, scale=1, digits=2):
    a = float(r[metric + '_mean']) * scale
    b = float(r[metric + '_seed_sd']) * scale
    return f'${a:.{digits}f}\\pm{b:.{digits}f}$'

def replace_once(text, old, new):
    assert text.count(old) == 1, (old[:90], text.count(old))
    return text.replace(old, new, 1)

main = (TEX / 'main.tex').read_text(encoding='utf8')
main = replace_once(main,
    '方法比较与计时刻画了后置补偿的接口和计算代价。',
    '另行执行的三图20种子流程计时显示，GNNDelete接入补偿后的部署后更新时间相对FairGU和FGU独立重实现分别减少47.6\%--73.7\%和67.6\%--90.6\%；该优势限于所测配置，并非所有后端均更快。')
main = replace_once(main,
    '因此，模块化接口带来的是实现与评价边界的分离，具体计算代价仍需测量。',
    '本文进一步在相同任务和冻结配置下实测不同维护路线的分阶段成本，区分既有模型的部署后更新与从头训练，不将历史训练成本计作本次维护优势。')
main = replace_once(main,
    '并报告补偿计算与访问要求，将方法的接口价值与公平、效用取舍联系起来。',
    '并通过三图20种子的六路线重跑联合报告公平、效用及部署后更新时间，检验固定后端维护的实测成本价值与访问要求。')
anchor = '\\subsection{数据、模型与参数设置}'
main = replace_once(main, anchor,
    '另设六路线成本重跑，沿用主要评价的23001--23020种子、固定划分与1\\%删除集合，但从原训练开始实际重新执行FIM、GNNDelete、各自接入补偿及FairGU、FGU-R。每个数据/种子使用相同任务人群，补偿为200步，配置沿用既有开发结果；新计时与同步测得的效用、公平单独报告，不替换主要同预算检验，也不构成新增的独立图或种子样本。全部路线在删除后以物理压缩保留图评价。\n\n' + anchor)
main = replace_once(main,
    '它与FairGU、PFComp-G共享补充评价的三个固定输入、种子12001--12010、划分和1\\%随机训练删除集合；',
    '它与FairGU、PFComp-G共享三个固定输入；既有补充比较使用种子12001--12010，六路线成本重跑使用23001--23020，各批内部共享划分和1\\%随机训练删除集合；')
main = replace_once(main,
    '对表\\ref{tab:strong}的10种子模型另行开展统一成员推断攻击（MIA）',
    '对Online Resource 1表\\ref{S-detail:tab:strong}所列既有10种子模型另行开展统一成员推断攻击（MIA）')

rows = []
for idx, (ds, title) in enumerate(datasets):
    if idx:
        rows.append(r'\midrule')
    for j, method in enumerate(methods):
        r = lookup[ds, method]
        prefix = rf'\multirow{{6}}{{*}}{{{title}}}' if j == 0 else ''
        values = [fmt(r, 'bacc', 100), fmt(r, 'sp', 100), fmt(r, 'eo', 100),
                  fmt(r, 'deployed_update_s')]
        rows.append(prefix + ' & ' + names.get(method, method) + ' & ' + ' & '.join(values) + r'\\')
table = r'''\begin{table}[!htbp]
\centering\scriptsize
\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.10}
\caption{六路线的公平、效用与部署后更新成本。同批重跑使用三个固定图、1\%随机训练节点删除及20个配对种子（23001--23020）；均值$\pm$样本标准差。前三项单位\%，最后一项为秒；$C$表示200步PFComp-G。$T_{\rm post}$为遗忘与补偿之和，包含相应验证及发布保存，不含初次训练。方法结构与训练预算不同，FGU-R为独立重实现。}\label{tab:strong}
\begin{tabular}{@{}llrrrr@{}}
\toprule
数据集 & 路线 & BAcc $\uparrow$ & SP $\downarrow$ & EOpp $\downarrow$ & $T_{\rm post}$ $\downarrow$\\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
start = main.index('\\subsection{与已有公平图遗忘方法的比较}')
end = main.index('真实群体DP阈值在Income/FIM', start)
section = r'''\subsection{与已有公平图遗忘方法的比较}
表\ref{tab:strong}将同一次六路线重跑的公平、效用与更新时间并列，保留未补偿后端以识别追加更新的代价。FairGU和FGU-R保留各自的模型结构与冻结训练流程；比较范围是统一任务条件下的系统路线，而非相同结构、训练预算或匹配输出质量的算法排名。原10种子比较及EOdds、阈值结果保留在Online Resource 1表\ref{S-detail:tab:strong}，不将其指标与新20种子计时拼接。FROG也报告节点删除实验，但公开结果采用不同图和请求抽样协议\cite{chen2025frog}；本实验未在共同协议下运行FROG。
''' + table + r'''
Pokec-z提供了较明确的效果与成本结合证据：GNNDelete+$C$与FairGU的平均BAcc分别为69.36\%和69.33\%，SP差距为2.41\%和4.83\%，EOpp差距为3.34\%和5.29\%，部署后更新时间则从10.75秒降至4.86秒，减少54.7\%。相对FGU-R，该路线更新时间减少90.6\%，但BAcc低0.36个百分点、EOpp差距高0.32个百分点，故不主张各项指标均占优。

Income呈现不同取舍：GNNDelete+$C$相对FairGU更新时间减少73.7\%，BAcc高3.48个百分点，但SP和EOpp差距分别高3.60和4.87个百分点。FairGU的Income采用既有默认迁移，并非充分调参后的最优配置。相对FGU-R，GNNDelete+$C$的BAcc高1.96个百分点、EOpp差距低3.22个百分点，SP均值接近（7.14\%与7.18\%）。这些均值比较不等同于预设非劣效或联合优势检验。

Pokec-n上外部路线比较的有利均值不能替代补偿自身的增量检验。例如GNNDelete的SP差距由2.18\%变为2.24\%，EOpp由2.63\%变为2.51\%；这一重跑仍未支持稳定的双指标公平改善。成本优势因而必须与数据及任务上的实际收益共同解释。

'''
main = main[:start] + section + main[end:]
main = replace_once(main, '真实群体DP阈值在Income/FIM',
    '在单独的既有10种子补充协议中，真实群体DP阈值在Income/FIM')
start = main.index('\\subsection{计算开销与实际集成}')
end = main.index('\\subsection{适用边界与遗忘后诊断}', start)
runtime = r'''\subsection{计算开销与实际集成}\label{sec:runtime}
PFComp-G的集成接口是遗忘模型的可训练状态、物理保留图及带任务标签和敏感属性的保留训练节点。固定教师和参数锚点从遗忘状态建立，完成后仅发布学生模型；公平目标及权重的调整集中在补偿阶段，不要求重新设计后端删除规则。

计时使用同一RTX5070Ti、PyTorch2.11.0+cu128及6个CPU线程，以CUDA同步后的墙钟计量。每个种子的原训练及删除均实际执行；同一原模型由FIM和GNNDelete共享，补偿复用对应遗忘状态。定义$T_{\rm post}=T_{\rm unlearn}+T_{\rm comp}$，初次训练作为独立阶段记录，不计入既有系统的本次更新。$T_{\rm unlearn}$包含删除、保留图重映射及核验、验证和未补偿状态保存；$T_{\rm comp}$包含学生复制、教师与锚点准备、分组及优化器构建、200步优化、验证和补偿状态保存。两种状态均保存，因此相加口径保留中间发布开销。测试指标在计时外计算，不参与模型选择。分阶段均值、标准差及组件总和见Online Resource 1表\ref{S-tab:routes-cost-full}。

三图上，GNNDelete+$C$的$T_{\rm post}$为4.36--4.89秒，相对FairGU减少47.6\%--73.7\%，相对FGU-R减少67.6\%--90.6\%；六个图/外部路线对照均在全部20个配对种子上更快。该结果支持所测固定配置下较低的部署后更新时间。FIM+$C$并未全面占优：在Pokec-z和Pokec-n上比FairGU的均值分别慢4.8\%和7.3\%，Income上比FGU-R慢3.7\%。

相对原后端，完整补偿的绝对追加耗时为FIM的1.44--1.60秒、GNNDelete的2.16--2.39秒。按阶段均值之比$\overline T_{\rm comp}/\overline T_{\rm unlearn}$，对应相对开销分别为16.5\%--19.2\%和87.5\%--98.0\%。因此，绝对耗时较短不意味着相对快速后端的追加开销可忽略。初次训练、从头组件总和及配对成本描述区间一并保留在Online Resource 1，不以历史训练成本扩大维护加速比。

各路线的架构、训练轮数和开发覆盖不同；固定顺序运行且每种子仅计一次实际流程，不能据此断言相同输出质量下的计算复杂度优势。计时也未测量公平目标变更后的重新开发、调参或人工改造成本。本文的成本结论限于已测系统路线，不将模块化接口解释为所有后端、更换目标或新数据上的普遍加速；新的隐私与安全要求仍须分别验证。
\FloatBarrier

'''
main = main[:start] + runtime + main[end:]
main = replace_once(main,
    '现有证据支持的是这一预测距离作用，尚不足以主张完整版具有显著的公平或效用优势。',
    '现有证据支持的是这一预测距离作用，尚不足以主张完整版具有显著的公平或效用优势。六路线重跑进一步显示，在所测三图与冻结配置下，GNNDelete接入补偿的部署后更新时间低于FairGU及FGU-R，Pokec-z同时呈现接近的平均效用与较小公平差距；该成本优势不覆盖所有后端。')
(TEX / 'main.tex').write_text(main, encoding='utf8')

full_rows = []
for idx, (ds, title) in enumerate(datasets):
    if idx:
        full_rows.append(r'\midrule')
    for j, method in enumerate(methods):
        r = lookup[ds, method]
        prefix = rf'\multirow{{6}}{{*}}{{{title}}}' if j == 0 else ''
        vals = [fmt(r, m) for m in ('initial_train_s', 'unlearn_s', 'compensation_s',
                                   'deployed_update_s', 'from_scratch_total_s')]
        full_rows.append(prefix + ' & ' + names.get(method, method) + ' & ' + ' & '.join(vals) + r'\\')
paired_rows = []
for ds, title in datasets:
    for c in comparisons['comparisons']:
        if c['dataset'] != ds:
            continue
        lo, hi = [100*x for x in c['ci95']]
        paired_rows.append(f"{title} & {names[c['method']]} & {c['control']} & "
                           f"${100*c['post_saving_fraction']:.1f}$ & $[{lo:.1f},{hi:.1f}]$ & "
                           f"{c['faster_seeds']}/20" + r'\\')

supp_section = r'''\subsection{六路线的分阶段成本与同步评价}\label{sec:routes-cost}
该批重跑沿用主要协议的三个固定输入、23001--23020种子、划分与1\%随机训练删除集合，重新执行原训练、删除及200步完整补偿。它用于测量冻结配置的系统路线成本，与主要同预算24项检验、旧协议10种子比较及其MIA分别解释，不把重复使用的种子计为新增独立观测。共完成180个运行阶段、360条路线记录；各数据/种子下六路线键唯一且完整。

硬件为同一NVIDIA GeForce RTX5070Ti，PyTorch2.11.0+cu128，6个CPU线程，启用确定性算法。每个种子按原生后端、FairGU、FGU-R的固定顺序执行，每阶段计一次实际墙钟，不将模型加载冒称训练；流程边界以CUDA同步，包含阶段内验证与状态保存，测试评价在计时外。进程启动、CUDA初始化、开发搜索、攻击和普通保留重训诊断不计入。原生GCN训练1000轮、GNNDelete删除200轮、PFComp-G补偿200步。FairGU执行2000轮敏感属性预训练和2000轮公平模型训练，再执行FIM删除；两个Pokec沿用既有开发配置，Income固定默认$\alpha=\beta=1$。FGU-R沿用表\ref{tab:fgu-config}配置，原训练500轮、聚合100轮、删后更新500轮，Pokec为20分片、Income为5分片，参数聚合为冻结规则。不同结构和训练预算构成不同系统路线，不是匹配质量的速度排名。

在每个数据/种子中，FIM和GNNDelete共享一次实际训练的原模型；各补偿路线复用对应实际遗忘状态，不再次训练或遗忘。表\ref{tab:routes-cost-full}中重复列出的训练、删除时间只用于逐路线记账，不应跨路线相加。定义
\begin{align}
T_{\rm post}&=T_{\rm unlearn}+T_{\rm comp},\\
T_{\rm sum}&=T_{\rm prep}+T_{\rm train}+T_{\rm unlearn}+T_{\rm comp}.
\end{align}
$T_{\rm prep}$包括输入读取、划分及请求载入和公共图整理；三个图的均值分别为0.058、0.024和0.023秒。$T_{\rm sum}$是这些已测阶段的组件和，并非包含全部进程与服务开销的单次连续端到端秒表。模型驻留后的更新以$T_{\rm post}$比较，不把初次训练视作本次维护节省。

原生$T_{\rm unlearn}$包含删除、保留图压缩及logit核验、验证与未补偿状态保存；完整$T_{\rm comp}$包含学生复制、教师前向、独立锚点、分组及优化器、200步优化、验证和补偿状态保存。阶段内保存保留中间$U$和最终$C$，未扣除可能在部署中省略的中间保存。FairGU与FGU-R的删除时间也包括保留图整理、发布状态及验证；它们无独立补偿阶段，记0。全部路线的BAcc、SP和EOpp均从同批最终输出计算，见主文表4；原10种子结果不用于填补此批计时的质量指标。

\begin{table}[!htbp]\centering\scriptsize
\setlength{\tabcolsep}{2.3pt}\renewcommand{\arraystretch}{1.10}
\caption{完整流程的分阶段成本，20个种子均值$\pm$样本标准差，单位秒。$C$为200步PFComp-G；初次训练虽在每种子实际执行，但在已有系统中属于历史成本。$T_{\rm sum}$另含公共准备时间，不能与单次连续端到端耗时等同。}\label{tab:routes-cost-full}
\begin{tabular}{@{}llrrrrr@{}}\toprule
图 & 路线 & 初次训练 & 遗忘 & 补偿 & $T_{\rm post}$ & $T_{\rm sum}$\\\midrule
''' + '\n'.join(full_rows) + r'''
\bottomrule\end{tabular}\end{table}\FloatBarrier

表\ref{tab:routes-cost-paired}报告$100(1-\overline T_{\rm ours}/\overline T_{\rm peer})$；正值为节省，负值为更慢。每个图内同步重采样配对种子20,000次（分析随机种子20261123），重新计算均值之比，取2.5\%和97.5\%分位数。区间是事后描述性区间，未作多重比较校正，不并入主要公平检验家族；“更快种子”按每个配对的$T_{\rm ours}<T_{\rm peer}$计数。
\begin{table}[!htbp]\centering\small
\setlength{\tabcolsep}{3pt}
\caption{部署后更新的配对成本比较。节省及区间单位为\%，均为本批冻结配置的描述统计；不保证新图、新设备或匹配质量时的同等优势。}\label{tab:routes-cost-paired}
\begin{tabular}{@{}lllrrr@{}}\toprule
图 & 本文路线 & 对照 & 节省 & 95\%描述区间 & 更快种子\\\midrule
''' + '\n'.join(paired_rows) + r'''
\bottomrule\end{tabular}\end{table}\FloatBarrier

按阶段均值之比，FIM的补偿相对开销在Pokec-z、Pokec-n、Income分别为16.5\%、19.2\%、10.8\%；GNNDelete分别为87.5\%、98.0\%、95.8\%。低绝对耗时不能替代这一相对开销评价。GNNDelete+$C$相对外部方法的较低成本也不代表输出质量逐项占优：Income相对FairGU仍有较大公平差距，Pokec-n相对自身$U$仍缺少稳定双指标收益。原始360行逐种子结果、18行汇总、冻结协议、配对分析及概率形状适配修正的追踪记录，随\path{supplement_data/routes_cost_20261123/}提供。FGU-R先将正类概率适配为两列概率再统一评价；首次形状不匹配的失败阶段完整重跑，不将失败输出计作完成数据。
\FloatBarrier

'''
# Numeric table reference in supplement is deliberately textual because the
# supplement does not import main. Replace with the stable main table label name.
supp_section = supp_section.replace('见主文表4', '见主文的六路线公平--效用--成本比较表')
s2_path = TEX / 'supplement_sections/s2_results.tex'
s2 = s2_path.read_text(encoding='utf8')
assert 'sec:routes-cost' not in s2
s2 = replace_once(s2, '\\subsection{旧协议的删除率与同预算控制}',
                  supp_section + '\\subsection{旧协议的删除率与同预算控制}')
s2 = replace_once(s2, 'PDF不再与此表和主文强比较重复绘制。',
                  'PDF不再与此表重复绘制；主文六路线表属于另一次20种子重跑。')
s2_path.write_text(s2, encoding='utf8')

s1_path = TEX / 'supplement_sections/s1_implementation.tex'
s1 = s1_path.read_text(encoding='utf8')
s1 = replace_once(s1,
    'CSV由稿件已报告的汇总表导出，并非新增的逐节点或逐种子原始观测。',
    '原有表格CSV由稿件已报告的汇总表导出，并非逐节点或逐种子原始观测。新增\\path{supplement_data/routes_cost_20261123/}单独提供六路线成本重跑的逐种子原始记录、汇总与协议，见第\\ref{sec:routes-cost}节。')
s1_path.write_text(s1, encoding='utf8')

bundle = TEX / 'supplement_data/routes_cost_20261123'
bundle.mkdir(exist_ok=True)
for file in ['routes.csv', 'summary.csv', 'protocol.json', 'paired_comparisons.json']:
    shutil.copy2(DATA / file, bundle / file)
shutil.copytree(DATA / 'errata', bundle / 'errata', dirs_exist_ok=True)
(bundle / 'README.txt').write_text('''Six-route fixed-recipe cost replay, 2026-11-23
360 per-seed route rows; 3 fixed graphs x 20 seeds x 6 routes.
Seeds 23001--23020 reuse the main evaluation splits/requests; they are not
additional independent observations beyond those fixed graph scenarios.
routes.csv: actual per-seed measurements and synchronized test endpoints.
summary.csv: mean and sample SD across 20 seeds per graph/route.
protocol.json: fixed settings, hardware, timing scope and source hashes.
paired_comparisons.json: post-hoc paired-seed descriptive bootstrap intervals.
errata/: probability-shape adaptation provenance. The failed FGU-R stage
was rerun completely; no failed metric output enters the 360-row roster.

All time values are seconds. Quality metrics are fractions in CSV/JSON;
manuscript quality tables multiply them by 100. Time saving is
100*(1-mean(ours)/mean(peer)); negative values mean slower.
Post = unlearn + compensation. Component total = shared prepare +
initial train + unlearn + compensation, not a continuous end-to-end timer.
Initial training and deletion were executed, not timed as checkpoint loads.
Native routes share their original model; compensated routes reuse deletion.
Validation and publication saves are timed; test evaluation is outside timing.
Different architectures and budgets: system-route comparison, not matched
quality or algorithm-complexity dominance. No engineering labor measured.
''', encoding='utf8')

usage_path = TEX / '使用说明.md'
usage = usage_path.read_text(encoding='utf8')
usage += '\n2026-11-23：正文方法比较表更新为同一次20种子六路线重跑的公平、效用与部署后更新成本；既有10种子强比较及其MIA仍单独保留。S2新增分阶段耗时与配对成本区间。supplement_data/routes_cost_20261123/提供新增逐种子成本CSV、汇总、协议和修正追踪，与原50张汇总表快照区分；supplement_data.zip已同步更新。\n'
usage_path.write_text(usage, encoding='utf8')

# Fix the FIM overhead range against the measured mean components.
main = (TEX / 'main.tex').read_text(encoding='utf8')
main = replace_once(main, '分别为16.5\\%--19.2\\%和87.5\\%--98.0\\%',
                    '分别为10.8\\%--19.2\\%和87.5\\%--98.0\\%')
(TEX / 'main.tex').write_text(main, encoding='utf8')

zip_path = TEX / 'supplement_data.zip'
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for file in sorted((TEX / 'supplement_data').rglob('*')):
        if file.is_file():
            archive.write(file, file.relative_to(TEX))
print('Integrated cost replay into main, S2 and submission data bundle.')
print('Backups:', BACKUP)
