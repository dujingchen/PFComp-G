# PFComp-G 跨图适用性实验

本实验检查固定补偿配方能否跨图使用，以及补偿前的特征能否预测冻结测试集上的结果。[冻结协议](protocol.json)给出了候选配方、种子、预设比较与评价阈值。

## 数据与设计

- **新训练图**为 German、Bail、Credit 和 NBA。主分析统一用 GCN、GNNDelete、1% 随机训练节点删除、每图 8 个种子。另在规模较小的 German 和 NBA 上运行 FIM。不同后端的公平权重不同，后端间结果对应完整配置。
- **历史起点**为 Pokec-Z、Pokec-N、Income，各取已有主实验中前 8 个种子的 U 检查点、划分和删除节点，重新运行同一组补偿和分类对照。它们用于解释已知数据集差异，不构成独立复现。
- **候选与对照**为 U（遗忘后原模型）、CE、StableCE、标准 C 和较轻权重 Mild。所有更新动作使用同一批保留训练节点、200 步与学习率 0.001。StableCE 与 C 的区别是公平权重。标准 C 用已有 Pokec 配方，Mild 用已有 Income 权重，二者均事先固定。
- **成功判据**为相对 U 的 BAcc 降幅至多 1 个百分点、SP 和 EOpp 均不增大、两项差距平均至少降低 0.5 个百分点。同时报告相对 StableCE 的结果、EOdds、常量预测，以及验证集通过后在测试集再次通过的比例。
- **事前指标**来自补偿前 U 和保留训练集、验证集，包含初始硬差距、训练与验证的有符号软差方向、验证软硬差方向、训练与验证软公平梯度余弦、与分类梯度的余弦、阈值附近预测占比和正类组别样本数。测试标签只用于评估终点。全图标签统计仅用于描述图构成。

German 表和边文件取自 [NIFTY 作者仓库](https://github.com/chirag-agarwall/nifty/tree/6c270c5ec736c5138d455609112cf6dfcc63dcca/dataset)。Bail 也取自该仓库，任务为预测 `RECID`。`TIME` 几乎直接暴露结果，故剔除 `TIME`、`FOLLOW`、敏感属性和标签，用剩余特征重建 10 近邻无向图。Credit 使用本地 [FairGU 数据与加载约定](https://github.com/LuoRenqiang/FairGU/tree/99a3beb)，在使用要求 reciprocal arcs 的 OpenGU GNNDelete 前将边对称化。NBA 使用本地 FairGNN 缓存中 313 个已知标签与敏感属性的节点及诱导子图。German 沿用原拓扑，原拓扑可能携带与敏感属性相关的信息。新增图的输入特征按固定传导式图进行缩放。

Credit 对称化在观测 Credit 结果之前确定。其他六图运行期间使用最初的程序快照，对它们的输入和训练流程没有影响。机器上的各运行目录分别保留输入文件摘要、代码摘要、逐种子结果和模型缓存。运行目录位于本项目的 `local_archive/applicability_20261109` 下。

## 复现

准备 NIFTY 的 `german.csv`、`german_edges.txt`、`bail.csv`，以及归档目录中已有的 FairGU、OpenGU、NBA 缓存和历史检查点。用已配置 CUDA 的 Python 执行以下命令，将三个目录替换为实际路径。复现时可直接用更新后的脚本在一个新输出目录运行全部图。

```powershell
python research/applicability_20261109/run.py --archive <existing-research-root> --inputs <raw-nifty-files> --output <new-output-directory>
python research/applicability_20261109/analyze.py <new-output-directory> --require-complete
```

分析脚本生成 `analysis.md` 和 `summary.json`，并核对 56 份数据集与种子记录及 96 个后端设置。每个种子重新划分同一张图，所以种子重复用于描述同图稳定性。跨图推断的观测单位是图，两个 Pokec 图还共享同一来源。
