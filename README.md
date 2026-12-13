# HGNNMF

**Hierarchical Graph Neural Network Based Multi-Feature Software Defect Prediction Method**

HGNNMF is a research implementation for class-level software defect prediction built with PyTorch and DGL. It combines instruction-level control flow, dependencies between classes, and static code metrics to predict whether a software class is defective. Each experiment trains on one project version and evaluates on a specified version. The test version can come from the same project or from a different project.

## Method Overview

1. **Control-flow graph (CFG) encoding.** Instruction types are represented as one-hot vectors. A GATv2 encoder extracts node features from the control-flow graph. Global attention pooling produces a graph-level representation at each layer. The encoder sums these representations to obtain the class's control-flow representation.
2. **Class dependency network (CDN) encoding.** Graph convolution aggregates normalized static code metrics along class dependencies. A separate linear layer projects the concatenation of the target class's own metrics and its control-flow representation.
3. **Defect classification.** A linear classifier combines the two feature representations to predict whether a class is defective. Training uses class-weighted cross-entropy to account for class imbalance.

## Environment Setup

```bash
git clone --depth 1 https://github.com/sdpopenprojects/HGNNMF.git
cd HGNNMF
python -m venv .venv
```

Activate the virtual environment with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell. Install compatible builds of PyTorch and DGL for your operating system and compute platform. The script uses `cuda:0` when PyTorch detects a CUDA device and uses the CPU otherwise. [PyTorch installation guide](https://pytorch.org/get-started/locally/) · [DGL installation guide](https://www.dgl.ai/pages/start.html)

Install the remaining Python dependencies.

```bash
python -m pip install numpy pandas torchmetrics tqdm
```

## Datasets

The experiment script loads graph data using paths relative to the repository root. Both the training version and the test version require the following CSV files.

| Graph type | Data directory | Required files |
| --- | --- | --- |
| Class dependency network (CDN) | `data/graph/cdn/raw/<project>/<version>/` | `nodes.csv`, `edges.csv` |
| Control-flow graphs (CFGs) | `data/graph/cfg/<project>/<version>/` | `nodes.csv`, `edges.csv`, `properties.csv` |

The CDN node table provides static metric vectors and binary defect labels. The CFG tables contain instruction types, control-flow edges, and the number of nodes in each graph. During training and evaluation, the script uses each CDN node index to look up its corresponding `cfg_id`.

| Project argument | Versions with both graph types | CDN metrics per class |
| --- | --- | ---: |
| `activemq` | `5.0.0`, `5.1.0`, `5.2.0`, `5.3.0` | 61 |
| `ant` | `1.5`, `1.6`, `1.7` | 24 |
| `hbase` | `0.94.0`, `0.95.0` | 61 |
| `hive` | `0.9.0`, `0.10.0` | 61 |
| `jruby` | `1.4.0`, `1.5.0` | 61 |
| `lucene` | `2.9.0`, `3.0.0` | 61 |

The training and test metric vectors must have the same dimensions and feature order. The current evaluation code reads the lines of code (LOC) from the 28th element (index `27`) of each test metric vector. Ant's metric vectors contain 24 elements, so evaluating on Ant requires supplying LOC values from a source aligned with the test data.

## Running Experiments

Run the command from the repository root. Pass the training project, training version, test project, test version, and number of independent runs in that order. Use the project names and version strings listed in the dataset table.

```text
python baseline_HGNNMF.py TRAIN_PROJECT TRAIN_VERSION TEST_PROJECT TEST_VERSION RUN_TIMES
```

**Within-project prediction.** Train on ActiveMQ `5.0.0` and test on ActiveMQ `5.1.0`.

```bash
python baseline_HGNNMF.py activemq 5.0.0 activemq 5.1.0 1
```

**Cross-project prediction.** Train on ActiveMQ `5.0.0` and test on HBase `0.94.0`.

```bash
python baseline_HGNNMF.py activemq 5.0.0 hbase 0.94.0 1
```

Each run initializes and trains a fresh model. By default, `sdpProcess` trains for 200 epochs with a batch size of 32 and uses Adam with a learning rate of `1e-4`. The CFG encoder has a hidden size of 32 and three GATv2 layers with three attention heads per layer and a dropout rate of `0.3`.

## Experiment Results

The script writes one CSV file per training and test version pair under `output/prediction/HGSFEM_new/`. The within-project example above produces `output/prediction/HGSFEM_new/activemq_5.0.0-activemq_5.1.0.csv`.

The CSV contains one row per completed run. Each row includes the training and test versions, classification metrics such as precision, recall, F1, AUC, and MCC, effort-aware ranking metrics such as Popt, and training and prediction times in seconds. Running the command again for the same pair overwrites the existing CSV with the results from the new invocation.

## Repository Structure

| Path | Contents |
| --- | --- |
| [`baseline_HGNNMF.py`](baseline_HGNNMF.py) | Graph data loaders, model definition, and entry point for training and evaluation |
| [`myProjectUtils.py`](myProjectUtils.py) | Device selection, class weight calculation, repeated runs, and CSV output |
| [`data/graph/`](data/graph/) | Precomputed graph data used in the experiments |
| [`data/code/`](data/code/) | Source code snapshots for selected project versions |
| [`data/tradition/`](data/tradition/) | Traditional software metric tables for selected project versions |
