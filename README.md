# HGNNMF

**基于分层图神经网络的多特征软件缺陷预测方法**

HGNNMF 是一个基于 PyTorch 和 DGL 的软件缺陷预测研究项目。模型融合指令级控制流、类之间的依赖关系和静态代码度量指标，对软件类进行缺陷二分类。每次实验使用一个项目版本训练，并在指定的项目版本上评估，支持同一项目不同版本之间的预测和跨项目预测。

## 方法概述

1. **控制流图（CFG）编码。** 使用独热编码表示指令类型，通过 GATv2 提取控制流图的节点特征。每层使用全局注意力池化得到图级表示，再将各层的表示相加，形成类的控制流表示。
2. **类依赖网络（CDN）编码。** 沿类依赖关系执行图卷积，聚合归一化后的静态度量指标。同时，将目标类自身的度量指标与其控制流表示拼接，并通过线性层投影。
3. **缺陷分类。** 线性分类器结合上述两路特征，预测类是否存在缺陷。训练采用按类别加权的交叉熵损失，以处理样本类别不均衡的问题。

## 环境配置


```bash
git clone --depth 1 https://github.com/sdpopenprojects/HGNNMF.git
cd HGNNMF
python -m venv .venv
```

在 Bash 中执行 `source .venv/bin/activate`，或在 PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，激活虚拟环境。根据操作系统和计算平台安装相互兼容的 PyTorch 与 DGL。PyTorch 检测到 CUDA 设备时，脚本会选择 `cuda:0`，否则使用 CPU。[PyTorch 安装指南](https://pytorch.org/get-started/locally/) · [DGL 安装指南](https://www.dgl.ai/pages/start.html)

安装其余 Python 依赖。

```bash
python -m pip install numpy pandas torchmetrics tqdm
```

## 数据集

实验脚本以仓库根目录为基准读取图数据。训练版本和测试版本均需提供以下两组 CSV 文件。

| 图类型 | 数据目录 | 必需文件 |
| --- | --- | --- |
| 类依赖网络（CDN） | `data/graph/cdn/raw/<project>/<version>/` | `nodes.csv`、`edges.csv` |
| 控制流图（CFG） | `data/graph/cfg/<project>/<version>/` | `nodes.csv`、`edges.csv`、`properties.csv` |

CDN 的节点表包含静态度量向量和二分类缺陷标签。CFG 的数据表包含指令类型、控制流边和各图的节点数。训练和评估时，脚本以 CDN 节点索引查找对应的 `cfg_id`。

| 项目参数 | 同时包含两类图数据的版本 | 每个类的 CDN 度量维数 |
| --- | --- | ---: |
| `activemq` | `5.0.0`, `5.1.0`, `5.2.0`, `5.3.0` | 61 |
| `ant` | `1.5`, `1.6`, `1.7` | 24 |
| `hbase` | `0.94.0`, `0.95.0` | 61 |
| `hive` | `0.9.0`, `0.10.0` | 61 |
| `jruby` | `1.4.0`, `1.5.0` | 61 |
| `lucene` | `2.9.0`, `3.0.0` | 61 |

训练集和测试集的度量向量必须具有相同的维数和特征顺序。当前评估代码从测试集度量向量的第 28 项（索引 `27`）读取代码行数（LOC）。Ant 的度量向量只有 24 维，因此使用 Ant 作为测试集时，需要为评估代码提供与数据对应的 LOC 来源。

## 运行实验

在仓库根目录执行命令。依次传入训练项目、训练版本、测试项目、测试版本和独立运行次数。项目名与版本号须与上表一致。

```text
python baseline_HGNNMF.py TRAIN_PROJECT TRAIN_VERSION TEST_PROJECT TEST_VERSION RUN_TIMES
```

**项目内预测。** 使用 ActiveMQ `5.0.0` 训练，在 ActiveMQ `5.1.0` 上测试。

```bash
python baseline_HGNNMF.py activemq 5.0.0 activemq 5.1.0 1
```

**跨项目预测。** 使用 ActiveMQ `5.0.0` 训练，在 HBase `0.94.0` 上测试。

```bash
python baseline_HGNNMF.py activemq 5.0.0 hbase 0.94.0 1
```

每次运行都会重新初始化并训练模型。`sdpProcess` 默认训练 200 轮，批大小为 32，使用 Adam 优化器，学习率为 `1e-4`。CFG 编码器的隐藏维数为 32，共有 3 层 GATv2，每层使用 3 个注意力头，Dropout 概率为 `0.3`。

## 实验结果

脚本为每组训练与测试版本生成一个 CSV 文件，存放在 `output/prediction/HGSFEM_new/`。上面的项目内预测示例对应 `output/prediction/HGSFEM_new/activemq_5.0.0-activemq_5.1.0.csv`。

每完成一次运行，CSV 中就会新增一条本次实验的记录。记录包含训练与测试版本、精确率、召回率、F1、AUC 和 MCC 等分类指标、Popt 等考虑检查成本的排序指标，以及以秒为单位的训练和预测耗时。再次执行同一组训练与测试版本的命令时，脚本会用本次运行的记录覆盖原有结果文件。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`baseline_HGNNMF.py`](baseline_HGNNMF.py) | 图数据加载、模型定义及训练和评估入口 |
| [`myProjectUtils.py`](myProjectUtils.py) | 设备选择、类别权重计算、重复实验和 CSV 输出 |
| [`data/graph/`](data/graph/) | 实验使用的预计算图数据 |
| [`data/code/`](data/code/) | 部分项目版本的源代码快照 |
| [`data/tradition/`](data/tradition/) | 部分项目版本的传统软件度量表 |
