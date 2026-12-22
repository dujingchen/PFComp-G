# KAIS 补充实验：完整补偿与简化公平微调

[协议](protocol.md)规定了对照、冻结配置和统计范围。本实验复用主实验物理压缩协议下的三张固定图、两个后端及各20个种子。它回答稳定项的增量价值，主实验的公平项检验单独保留。

## 运行

`run.py` 复用 `D:/newshiyan/research/kais_submission_20261024` 中的主实验检查点、划分和诊断脚本。运行需要已经配置 CUDA、OpenGU 与 FairGU 的实验环境。换机器时须让脚本定位到原实验归档。原图与诊断特征仅在本地保留。

```powershell
python research/kais_matched_20261115/run.py --output <root>/pokec_z --datasets pokec_z
python research/kais_matched_20261115/run.py --output <root>/pokec_n --datasets pokec_n
python research/kais_matched_20261115/run.py --output <root>/income --datasets income
python research/kais_matched_20261115/analyze.py <root> --stage metrics
python research/kais_matched_20261115/analyze.py <root> --stage mia --dataset pokec_z
python research/kais_matched_20261115/analyze.py <root> --stage mia --dataset pokec_n
python research/kais_matched_20261115/analyze.py <root> --stage mia --dataset income
python research/kais_matched_20261115/analyze.py <root> --stage mia-summary
```

每个图目录下的 `manifest.json` 记录执行代码、配置的摘要，以及框架和设备版本。逐种子 `complete.json` 含六种模型状态的测试指标与参照距离。`metrics.json` 汇总完整版减简化版的配对结果，`mia_summary.json` 汇总留一种子的判别结果。真实图重复共享同一批节点，区间只描述固定图和本协议的种子波动。攻击折还共享训练数据，其区间仅作描述。攻击使用原图辅助回放，评价范围超出物理压缩后的发布接口。

Income/GNNDelete 的特征访问对照固定同一批模型、匹配样本、留一划分与判别器。它比较预测信息与白盒特征，并加入普通及两种组合重训参照。脚本会检查原白盒条件下的 U、Full、Simple 逐种子结果与既有记录一致。

```powershell
python research/kais_matched_20261115/income_diagnostic.py <root> --models <archived-replication>/models
```

输出为 `<root>/income_diagnostic.json`，包含均值、描述性配对区间与逐种子 AUC。

## 删除前后回放

`deletion_transition.py` 在主要协议的冻结测试节点上回放原模型、仅改变输入图的原模型、FIM 与 GNNDelete 的遗忘状态。脚本在每个后端单元校验冻结测试节点编号及与归档遗忘 logit 的误差。

```powershell
python research/kais_matched_20261115/deletion_transition.py <root>/deletion_transition.json
```

## 公平权重敏感性

[实验协议](weight_sweep_protocol.md)定义审查集候选选择、配对容差及冻结测试报告范围。每种子 JSON 保留完整审查网格、入选配置及入选模型的测试指标。汇总文件包含可配对比例、测试匹配比例及相对于共同重训参照的距离。

```powershell
python research/kais_matched_20261115/weight_sweep.py <output>
```

脚本启用确定性 CUDA 算子，并在清单中记录设置与源码哈希。默认 CUDA 的初次结果保存在 `local_archive/kais_weight_20261115`，确定性复算保存在 `local_archive/kais_weight_deterministic_20261115`。两者采用同一选择协议，分别保留，正文以确定性复算为主。
