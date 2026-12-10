import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torchmetrics
import pandas as pd
from tqdm import tqdm
from utilities.PerformanceMeasure import get_measure
from utilities.RankMeasure import rank_measure
import ast


class MyUtils(object):
    @staticmethod
    def try_gpu(i=0):
        if i < 0:
            return torch.device("cpu")
        if torch.cuda.device_count() >= i + 1:
            return torch.device(f"cuda:{i}")
        return torch.device("cpu")

    @staticmethod
    def class_weight(y, device):
        neg, pos = np.bincount(y.tolist())
        weight = [(1.0 / neg) * (pos + neg) / 2.0, (1.0 / pos) * (pos + neg) / 2.0]
        return torch.FloatTensor(weight).to(device)

    @staticmethod
    def weight_init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)

    @staticmethod
    def train_epoch(net, train_iter, loss, weight, updater, device):
        if isinstance(net, torch.nn.Module):
            net.train()

        metric = MyAccumulator(3)

        for X, y in train_iter:
            X = X.to(device)
            y = y.to(device)
            y_hat = net(X)
            l = loss(y_hat, y, weight=weight)
            updater.zero_grad()
            l.backward()
            updater.step()
            with torch.no_grad():
                metric.add(
                    l * X.shape[0],
                    MyUtils.accuracy(y_hat, y),
                    y.numel(),
                )
        return metric[0] / metric[2], metric[1] / metric[2]

    @staticmethod
    def commonMain(
            runTimes,
            trainProjectName,
            trainProjectVersion,
            testProjectName,
            testProjectVersion,
            prediction_dir,
            sdpProcess,
    ):
        predictionDF = pd.DataFrame(
            {
                "RunTimes": [], "TrainProjectName": [], "TrainProjectVersion": [],
                "TestProjectName": [], "TestProjectVersion": [],
                "precision": [], "recall": [], "pf": [], "F1": [], "AUC": [], "g_measure": [], "g_mean": [], "bal": [],
                "MCC": [],
                "Popt": [], "cErecall": [], "cEprecision": [], "cEfmeasure": [], "cMCC": [], "cPMI": [], "cIFA": [],
                "cPCI": [],
                "c_ROI_PII": [], "c_ROI_PCI": [], "ceIFA": [], "mRecall": [], "mPrecision": [], "mfmeasure": [],
                "mMCC": [],
                "mPMI": [], "mIFA": [], "mPCI": [], "m_ROI_PII": [], "m_ROI_PCI": [], "meIFA": [], "train_time": [],
                "pred_time": []
            }
        )
        predictionDF = predictionDF.astype(
            {
                "RunTimes": int,
                "TrainProjectName": str,
                "TrainProjectVersion": str,
                "TestProjectName": str,
                "TestProjectVersion": str,
                "precision": float, "recall": float, "pf": float, "F1": float, "AUC": float,
                "g_measure": float, "g_mean": float, "bal": float, "MCC": float,
                "Popt": float, "cErecall": float, "cEprecision": float, "cEfmeasure": float, "cMCC": float,
                "cPMI": float, "cIFA": float, "cPCI": float, "c_ROI_PII": float, "c_ROI_PCI": float, "ceIFA": float,
                "mRecall": float, "mPrecision": float, "mfmeasure": float, "mMCC": float,
                "mPMI": float, "mIFA": float, "mPCI": float, "m_ROI_PII": float, "m_ROI_PCI": float, "meIFA": float,
                "train_time": float, "pred_time": float
            }
        )

        for i in tqdm(range(runTimes)):
            print(
                "RunTimes {} : {}--{}-----{}--{}\n".format(
                    i + 1,
                    trainProjectName,
                    trainProjectVersion,
                    testProjectName,
                    testProjectVersion,
                ),
                flush=True,
            )

            evam = sdpProcess(
                trainProjectName,
                trainProjectVersion,
                testProjectName,
                testProjectVersion,
                MyUtils.try_gpu(),
            )

            predictionDF = pd.concat(
                [
                    predictionDF,
                    pd.DataFrame(
                        {
                            "RunTimes": [i + 1],
                            "TrainProjectName": [trainProjectName],
                            "TrainProjectVersion": [trainProjectVersion],
                            "TestProjectName": [testProjectName],
                            "TestProjectVersion": [testProjectVersion],

                            # ===== classification =====
                            "precision": [evam[0]],
                            "recall": [evam[1]],
                            "pf": [evam[2]],
                            "F1": [evam[3]],
                            "AUC": [evam[4]],
                            "g_measure": [evam[5]],
                            "g_mean": [evam[6]],
                            "bal": [evam[7]],
                            "MCC": [evam[8]],

                            # ===== core effort =====
                            "Popt": [evam[9]],
                            "cErecall": [evam[10]],
                            "cEprecision": [evam[11]],
                            "cEfmeasure": [evam[12]],
                            "cMCC": [evam[13]],
                            "cPMI": [evam[14]],
                            "cIFA": [evam[15]],
                            "cPCI": [evam[16]],
                            "c_ROI_PII": [evam[17]],
                            "c_ROI_PCI": [evam[18]],
                            "ceIFA": [evam[19]],

                            # ===== mining metrics =====
                            "mRecall": [evam[20]],
                            "mPrecision": [evam[21]],
                            "mfmeasure": [evam[22]],
                            "mMCC": [evam[23]],
                            "mPMI": [evam[24]],
                            "mIFA": [evam[25]],
                            "mPCI": [evam[26]],
                            "m_ROI_PII": [evam[27]],
                            "m_ROI_PCI": [evam[28]],
                            "meIFA": [evam[29]],

                            # ===== time =====
                            "train_time": [evam[30]],
                            "pred_time": [evam[31]],
                        },
                    ),
                ],
                ignore_index=True,
            )

            MyUtils.printMetrics(evam)

            predictionDF.to_csv(
                prediction_dir
                + "{}_{}-{}_{}.csv".format(
                    trainProjectName,
                    trainProjectVersion,
                    testProjectName,
                    testProjectVersion,
                ),
                index=None,
            )

    @staticmethod
    def printMetrics(metrics):
        # 安全地获取值，无论是张量还是浮点数
        def safe_item(val):
            return val.item() if hasattr(val, 'item') else val

        print(
            "===========P=============\n{}\n===========R=============\n{}\n===========F1=============\n{}\n===========AUC=============\n{}\n===========MCC=============\n{}".format(
                safe_item(metrics[0]),
                safe_item(metrics[1]),
                safe_item(metrics[3]),
                safe_item(metrics[4]),
                safe_item(metrics[8]),
            ),
            flush=True,
        )

    @staticmethod
    def evaluate(net, data_iter, device, testProjectName, testVersion, computeF1=False):
        if isinstance(net, torch.nn.Module):
            net.eval()
        net.to(device)

        labels, preds, probs = [], [], []

        with torch.no_grad():
            for X, y in data_iter:
                X = X.to(device)
                y = y.to(device)
                y_hat = net(X)
                prob = F.softmax(y_hat, dim=1)
                preds.append(y_hat.argmax(1))
                probs.append(prob[:, 1].cpu())
                labels.append(y)

        true_y = torch.cat(labels).cpu().numpy()
        predict_y = torch.cat(preds).cpu().numpy()
        predict_prob = torch.cat(probs).cpu().numpy()

        precision, recall, pf, F1, AUC, g_measure, g_mean, bal, MCC = get_measure(
            true_y, predict_y
        )

        #         nodes_file = f"./data/graph/cdn/raw/{testProjectName}/{testVersion}/nodes.csv"
        #         nodes_df = pd.read_csv(nodes_file)

        #         LOC = np.array([
        #             ast.literal_eval(m)[27]
        #             for m in nodes_df["node_metrics"]
        #         ])
        # 读取传统 CSV 文件
        tradition_file = "./data/tradition/{}/{}.csv".format(testProjectName, testVersion)
        tradition_df = pd.read_csv(tradition_file)

        # 从 CountLineCode 列获取 LOC
        LOC = tradition_df["CountLineCode"].values

        Popt, cErecall, cEprecision, cEfmeasure, cMCC, cPMI, cIFA, cPCI, c_ROI_PII, c_ROI_PCI, ceIFA, mRecall, mPrecision, mfmeasure, mMCC, mPMI, mIFA, mPCI, m_ROI_PII, m_ROI_PCI, meIFA = rank_measure(
            predict_prob, LOC, true_y)

        return [
            precision, recall, pf, F1, AUC, g_measure, g_mean, bal, MCC, Popt, cErecall, cEprecision, cEfmeasure, cMCC,
            cPMI, cIFA, cPCI, c_ROI_PII, c_ROI_PCI, ceIFA, mRecall, mPrecision, mfmeasure, mMCC, mPMI, mIFA, mPCI,
            m_ROI_PII, m_ROI_PCI, meIFA
        ]
        # if computeF1:
        #     return (
        #         torchmetrics.functional.precision(
        #             torch.cat(preds), torch.cat(labels), "binary"
        #         ),
        #         torchmetrics.functional.recall(
        #             torch.cat(preds), torch.cat(labels), "binary"
        #         ),
        #         torchmetrics.functional.fbeta_score(
        #             torch.cat(preds), torch.cat(labels), "binary", beta=1.0
        #         ),
        #         torchmetrics.functional.auroc(
        #             torch.cat(preds).float(), torch.cat(labels), "binary"
        #         ),
        #         torchmetrics.functional.matthews_corrcoef(
        #             torch.cat(preds).float(), torch.cat(labels), "binary"
        #         ),
        #     )
        # else:
        #     return (
        #         torchmetrics.functional.accuracy(
        #             torch.cat(preds), torch.cat(labels), "binary"
        #         ),
        #         torchmetrics.functional.precision(
        #             torch.cat(preds), torch.cat(labels), "binary"
        #         ),
        #         torchmetrics.functional.recall(
        #             torch.cat(preds), torch.cat(labels), "binary"
        #         ),
        #     )

    @staticmethod
    def train(
            net,
            train_iter,
            test_iter,
            testProjectName,
            testVersion,
            num_epochs,
            updater,
            device,
            printEpochs=64,
    ):
        net.apply(MyUtils.weight_init)
        weight = MyUtils.class_weight(train_iter.dataset.labels.numpy(), device)
        net.to(device)
        for epoch in range(num_epochs):
            train_loss, train_acc = MyUtils.train_epoch(
                net, train_iter, F.cross_entropy, weight, updater, device
            )
            evam = MyUtils.evaluate(net, test_iter, device, testProjectName, testVersion)
            if epoch % printEpochs == 0:
                print(
                    "Epoch {}: train loss {:.4f}  train acc: {:.5f}  test acc {:.5f}  test P {:.5f}  test R {:.5f}\n".format(
                        epoch, train_loss, train_acc, evam[0], evam[1], evam[2]
                    ),
                    flush=True,
                )

    @staticmethod
    def accuracy(y_hat, y):
        """Compute the number of correct predictions.
        Defined in :numref:`sec_softmax_scratch`"""
        if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
            y_hat = argmax(y_hat, axis=1)
        cmp = astype(y_hat, y.dtype) == y
        return float(reduce_sum(astype(cmp, y.dtype)))

    @staticmethod
    def tokenizerEncode(tokenizer, item):
        input_ids = tokenizer.encode(
            text=item,
            add_special_tokens=True,
            max_length=512,
            truncation=True,
            padding=False,
        )

        num_pads = 512 - len(input_ids)
        padded_input = input_ids + [tokenizer.pad_token_id] * num_pads
        atten_mask = [1] * len(input_ids) + [0] * num_pads

        return [padded_input, atten_mask]


class MyAccumulator(object):
    """For accumulating sums over `n` variables."""

    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


reduce_sum = lambda x, *args, **kwargs: x.sum(*args, **kwargs)
argmax = lambda x, *args, **kwargs: x.argmax(*args, **kwargs)
astype = lambda x, *args, **kwargs: x.type(*args, **kwargs)
