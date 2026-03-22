import os
import re
import random
import numpy as np
import pandas as pd

import torch
import torch.utils.data as data


class TCGA_Survival(data.Dataset):
    def __init__(self, excel_file, folder='plip', skip_missing=True):
        """
        Args:
            excel_file: CSV文件路径
            folder: 特征文件夹名称 (plip/resnet50等)
            skip_missing: 是否跳过缺失的特征文件，默认True
        """
        self.folder = folder
        self.skip_missing = skip_missing
        # 设置特征文件的基础路径
        self.base_feature_path = '/home/tinama/anbohan/Mamba/KMG-Mamba-main/Survival'

        # 文件缓存：存储每个目录下的文件前缀到完整文件名的映射
        self._file_cache = {}

        print('[dataset] loading dataset from %s' % (excel_file))
        rows = pd.read_csv(excel_file)

        # 预先构建文件缓存并检查缺失文件
        rows = self._precheck_and_filter(rows)

        self.rows = self.disc_label(rows)
        label_dist = self.rows['Label'].value_counts().sort_index()
        print('[dataset] discrete label distribution: ')
        print(label_dist)
        print('[dataset] dataset from %s, number of cases=%d' % (excel_file, len(self.rows)))

    def _extract_prefix(self, filename):
        """
        从文件名中提取前缀（不含UUID部分）
        """
        name_without_ext = filename.replace('.pt', '')
        uuid_pattern = r'\.[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$'
        prefix = re.sub(uuid_pattern, '', name_without_ext)
        return prefix

    # def _get_feature_dirs(self, dataset_name):
    #     """获取可能的特征目录列表"""
    #     folder_upper = self.folder.upper() if self.folder.lower() == 'plip' else self.folder
    #     dirs = [
    #         os.path.join(self.base_feature_path, dataset_name, 'pt_files', folder_upper),
    #         os.path.join(self.base_feature_path, dataset_name, 'pt_files', self.folder),
    #     ]
    #     return list(set(dirs))  # 去重
    def _get_feature_dirs(self, dataset_name):
        """获取可能的特征目录列表"""
        # 目录名映射：统一处理大小写问题
        folder_mapping = {
            'plip': 'PLIP',
            'resnet50': 'ResNet50',
            # 可以继续添加其他特征类型
        }

        folder_name = folder_mapping.get(self.folder.lower(), self.folder)

        dirs = [
            os.path.join(self.base_feature_path, dataset_name, 'pt_files', folder_name),
            os.path.join(self.base_feature_path, dataset_name, 'pt_files', self.folder),
            os.path.join(self.base_feature_path, dataset_name, 'pt_files', self.folder.upper()),
            os.path.join(self.base_feature_path, dataset_name, 'pt_files', self.folder.lower()),
        ]
        return list(set(dirs))  # 去重
    def _build_file_cache(self, directory):
        """为指定目录构建文件前缀到完整文件名的映射缓存"""
        if directory in self._file_cache:
            return self._file_cache[directory]

        cache = {}
        if os.path.exists(directory):
            for filename in os.listdir(directory):
                if filename.endswith('.pt'):
                    prefix = self._extract_prefix(filename)
                    cache[prefix] = filename

        self._file_cache[directory] = cache
        return cache

    def _find_file(self, path):
        """
        根据CSV中的路径找到实际的特征文件
        返回: (找到的路径, None) 或 (None, 错误信息)
        """
        # 获取数据集名称
        dataset_name = None
        if 'TCGA-LUAD' in path:
            dataset_name = 'LUAD'
        elif 'TCGA-LUSC' in path:
            dataset_name = 'LUSC'
        elif 'TCGA-BRCA' in path:
            dataset_name = 'BRCA'
        elif 'TCGA-BLCA' in path:
            dataset_name = 'BLCA'
        else:
            match = re.search(r'TCGA-([A-Z]+)', path)
            if match:
                dataset_name = match.group(1)

        if dataset_name is None:
            return None, f"Cannot extract dataset name from path: {path}"

        filename = os.path.basename(path)
        target_prefix = self._extract_prefix(filename)

        # 获取特征目录
        feature_dirs = self._get_feature_dirs(dataset_name)

        for feature_dir in feature_dirs:
            # 方式1：直接匹配完整文件名
            direct_path = os.path.join(feature_dir, filename)
            if os.path.exists(direct_path):
                return direct_path, None

            # 方式2：通过前缀匹配
            cache = self._build_file_cache(feature_dir)
            if target_prefix in cache:
                return os.path.join(feature_dir, cache[target_prefix]), None

        # 方式3：尝试原始路径
        if os.path.exists(path):
            return path, None

        return None, f"File not found for prefix '{target_prefix}' in {feature_dirs}"

    def _precheck_and_filter(self, rows):
        """
        预检查所有文件是否存在，并可选地过滤掉缺失的样本
        """
        print('[dataset] Pre-checking feature files...')

        missing_samples = []
        valid_indices = []

        for idx, row in rows.iterrows():
            wsi_paths = row['WSI']
            all_found = True

            # 检查该样本的所有WSI文件
            for single_path in wsi_paths.split(';'):
                found_path, error = self._find_file(single_path.strip())
                if found_path is None:
                    all_found = False
                    missing_samples.append((row['ID'], single_path.strip(), error))
                    break

            if all_found:
                valid_indices.append(idx)

        # 报告缺失情况
        if missing_samples:
            print(f'[dataset] WARNING: {len(missing_samples)} samples have missing feature files:')
            for sample_id, path, error in missing_samples[:10]:  # 只显示前10个
                print(f'  - {sample_id}: {os.path.basename(path)}')
            if len(missing_samples) > 10:
                print(f'  ... and {len(missing_samples) - 10} more')

            if self.skip_missing:
                print(f'[dataset] Skipping {len(missing_samples)} samples with missing files')
                rows = rows.loc[valid_indices].reset_index(drop=True)
            else:
                raise RuntimeError(
                    f"Found {len(missing_samples)} samples with missing feature files. "
                    f"Set skip_missing=True to skip them, or check your feature files."
                )
        else:
            print('[dataset] All feature files found!')

        return rows

    def get_split(self, fold=0):
        random.seed(1)
        ratio = 0.2
        assert 0 <= fold <= 4, 'fold should be in 0 ~ 4'
        sample_index = random.sample(range(len(self.rows)), len(self.rows))
        num_split = round((len(self.rows) - 1) * ratio)
        if fold < 1 / ratio - 1:
            val_split = sample_index[fold * num_split: (fold + 1) * num_split]
        else:
            val_split = sample_index[fold * num_split:]
        train_split = [i for i in sample_index if i not in val_split]
        print("[dataset] training split: {}, validation split: {}".format(len(train_split), len(val_split)))
        return train_split, val_split

    def read_WSI(self, path):
        """读取WSI特征文件"""
        path_list = path.split(';')
        wsi_list = []

        for single_path in path_list:
            found_path, error = self._find_file(single_path.strip())

            if found_path is None:
                raise RuntimeError(f"Cannot find feature file: {error}")

            try:
                wsi = torch.load(found_path)
                wsi_list.append(wsi)
            except Exception as e:
                raise RuntimeError(f"Failed to load {found_path}: {e}")

        wsi = torch.cat(wsi_list, dim=0)
        return wsi

    def __getitem__(self, index):
        case = self.rows.iloc[index, :].values.tolist()
        Study, ID, Event, Status, WSI = case[:5]
        Label = case[-1]
        Censorship = 1 if int(Status) == 0 else 0
        WSI = self.read_WSI(WSI)
        return (ID, WSI, Event, Censorship, Label)

    def __len__(self):
        return len(self.rows)

    def disc_label(self, rows):
        n_bins, eps = 4, 1e-6
        uncensored_df = rows[rows['Status'] == 1]
        disc_labels, q_bins = pd.qcut(uncensored_df['Event'], q=n_bins, retbins=True, labels=False)
        q_bins[-1] = rows['Event'].max() + eps
        q_bins[0] = rows['Event'].min() - eps
        disc_labels, q_bins = pd.cut(rows['Event'], bins=q_bins, retbins=True, labels=False, right=False,
                                     include_lowest=True)
        disc_labels = disc_labels.values.astype(int)
        disc_labels[disc_labels < 0] = -1
        rows.insert(len(rows.columns), 'Label', disc_labels)
        return rows


if __name__ == '__main__':
    dataset = TCGA_Survival(
        '/home/tinama/anbohan/Mamba/KMG-Mamba-main/Survival/csv/LUAD_Splits.csv',
        folder='PLIP',
        skip_missing=True  # 设为False可以查看完整的缺失文件列表
    )
    train_split, val_split = dataset.get_split(fold=0)
    print(f"\nTrain: {len(train_split)}, Val: {len(val_split)}")

    # 测试加载第一个样本
    print("\n[Test] Loading first sample...")
    sample = dataset[0]
    print(f"[Test] Sample ID: {sample[0]}, Feature shape: {sample[1].shape}")