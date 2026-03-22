import os
import csv
import random
import numpy as np

import torch
from torch.utils.data import Sampler


class SubsetSequentialSampler(Sampler):
    """Samples elements sequentially from a given list of indices, without replacement.
    Arguments:
        indices (sequence): a sequence of indices
    """

    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def make_weights_for_balanced_classes_split(dataset):
    num_classes = 4
    N = float(len(dataset))
    cls_ids = [[] for i in range(num_classes)]
    for idx in range(len(dataset)):
        label = dataset.cases[idx][4]
        cls_ids[label].append(idx)
    weight_per_class = [N / len(cls_ids[c]) for c in range(num_classes)]
    weight = [0] * int(N)
    for idx in range(len(dataset)):
        label = dataset.cases[idx][4]
        weight[idx] = weight_per_class[label]
    return torch.DoubleTensor(weight)


def set_seed(seed=7):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CV_Meter():
    """
    交叉验证结果记录器，支持任意K折
    """

    def __init__(self, fold=10):
        """
        Args:
            fold: 交叉验证的折数，默认10
        """
        self.fold = fold
        # 动态生成header
        self.header = ["folds"] + [f"fold {i}" for i in range(fold)] + ["mean", "std"]
        self.epochs = ["epoch"]
        self.cindex = ["cindex"]

    def updata(self, score, epoch):
        """
        更新一个fold的结果

        Args:
            score: 当前fold的c-index得分
            epoch: 当前fold的最佳epoch
        """
        self.epochs.append(epoch)
        self.cindex.append(round(score, 4))

    def save(self, path):
        """
        保存结果到CSV文件

        Args:
            path: 保存路径
        """
        # 计算已记录的fold数量
        recorded_folds = len(self.cindex) - 1  # 减去"cindex"标签

        if recorded_folds > 0:
            # 计算mean和std（只对已记录的fold计算）
            scores = self.cindex[1:recorded_folds + 1]
            self.cindex.append(round(np.mean(scores), 4))
            self.cindex.append(round(np.std(scores), 4))

        print("save evaluation results to", path)

        # 动态调整header以匹配实际记录的fold数
        if recorded_folds != self.fold:
            actual_header = ["folds"] + [f"fold {i}" for i in range(recorded_folds)] + ["mean", "std"]
        else:
            actual_header = self.header

        with open(path, "w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(actual_header)
            writer.writerow(self.epochs)
            writer.writerow(self.cindex)

    def get_summary(self):
        """
        获取汇总统计信息

        Returns:
            dict: 包含mean和std的字典
        """
        recorded_folds = len(self.cindex) - 1
        if recorded_folds > 0:
            scores = self.cindex[1:recorded_folds + 1]
            return {
                'mean': round(np.mean(scores), 4),
                'std': round(np.std(scores), 4),
                'scores': scores
            }
        return {'mean': 0, 'std': 0, 'scores': []}