# PFComp-G 条件适用性确认

本轮包含一组受控机制实验和一组真实图确认实验。前者检验公平修正能否沿用相同的群体偏差信号，后者检验实际 GNNDelete 设置下的收益和候选筛选条件。[前一轮探索结果](../applicability_20261109/report.md)用于确定本轮候选条件。

## 受控机制实验

使用独立生成的 TRAIN、VAL、AUDIT、TEST 图分量。每个分量有 2,048 个节点，两个敏感组等大。模型是图邻域残差平均和可训练二分类得分头。用两个噪声特征通道，其中一个带有群体偏移，另一个只有噪声。两通道在初始模型中的系数相等，因此交换其位置不会改变任何初始预测。

每个种子在相同 TRAIN 和 VAL 上拟合 PFComp-G 和 StableCE。在对齐条件下，AUDIT 和 TEST 的群体偏移仍在原来的特征通道。在换位条件下，偏移移到训练时仅含噪声的通道。再分别比较两组真实正类率相同（50% 对 50%）和相差 40 个百分点（30% 对 70%）的设置。对齐与换位共享同一模型拟合、图、标签和初始测试预测。确认阶段固定 32 个新种子，开发阶段种子单独存档。该实验隔离了补偿步骤的机制，真实图实验另行评估遗忘算法的完整流程。

## 真实图确认

五张已知图使用新的固定种子，另加入 Sport 和 Occupation。后两张图来自同一个 Twitter 基准来源，Sport 与上一轮 NBA 的已标注图有 295 个共同用户。它提供了不同图构造和预测任务，用户并非独立抽样。Occupation 与上一轮 NBA 没有共同用户，原始文件中有 16 个用户 ID 的源标签冲突，移除了所有冲突记录和相关边。两图使用已发布的 768 维 BERT 向量，向量仍可能包含任务及群体的间接线索。精确来源、样本处理和摘要见本地 `external_data/provenance.json`。[作者论文](https://arxiv.org/abs/2403.06017) · [作者仓库](https://github.com/XweiQ/Benchmark-GraphFairness)

统一使用 GCN、GNNDelete 和随机删除 1% 训练节点。每图 16 个固定种子。补偿更新沿用原始保留数据损失。标准配方与轻权重的公平系数分别为 0.5 和 0.05，StableCE 的公平系数为零。其余优化设置相同。验证与审查节点在同一传导式图上互不重叠，最终测试标签不用于筛选或参数选择。两种候选都测完，包括预检没有通过的设置。详见[真实图协议](real_protocol.json)。

## 评价与复现

实质性公平改善定义为相对 U 和 StableCE，SP 与 EOpp 均改善、两者平均差距降低超过 0.5 个百分点，同时 BAcc 下降小于 1 个百分点。确认使用配对单侧检验和预设检验族内的 Holm 校正。对“低于门槛”单独进行反向检验，其余结果标记为不确定或支持不足。真实图的种子重复用于推断固定图上的运行波动。条件分层采用图等权，仍以本轮图面板为范围。

准备上一轮的 `gpu_credit/staged_data`、由 `prepare_external.py` 转换的外部数据 NPZ，以及 `D:\newshiyan` 中的归档后端。将下列目录占位符替换为本机路径。独立复验固定 160 个新种子，只检验正类率相同的两种通道条件，两轮统计分别报告。

```powershell
python research/conditional_20261109/mechanism.py --phase confirm --output <mechanism-results>
python research/conditional_20261109/mechanism_replication.py --output <replication-results>
python research/conditional_20261109/real.py --archive <archive> --data <staged-data> --external-data <external-data> --output <real-results> --datasets pokec_z pokec_n income credit bail sport occupation
python research/conditional_20261109/analyze.py --kind mechanism <mechanism-results> --require-complete
python research/conditional_20261109/analyze.py --kind mechanism_replication <replication-results> --require-complete
python research/conditional_20261109/analyze.py --kind real <real-results> --protocol research/conditional_20261109/real_protocol.json --require-complete
```

每个结果目录包含逐种子记录和代码、输入摘要。真实图并行运行时，在统计前按图合并逐种子记录。原始数据、模型和结果存放于 `local_archive/conditional_20261109`。
