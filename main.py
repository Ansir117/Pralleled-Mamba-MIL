from __future__ import print_function

import argparse
import os

# internal imports
from utils.file_utils import save_pkl, load_pkl
from utils.utils import *
from utils.core_utils import train  # 使用修改后的 core_utils
from datasets.dataset_generic import Generic_MIL_Dataset
from datetime import datetime  # 添加datetime导入
from modules.rrt_trans import RRTMIL

# pytorch imports
import torch
import pandas as pd
import numpy as np
import time  # 新增：用于计算推理时间

# Generic training settings
parser = argparse.ArgumentParser(description='Configurations for WSI Training')
parser.add_argument('--data_root_dir', type=str,
                    default='/home/tinama/anbohan/Mamba/KMG-Mamba-main/TCGA-NSCLC/ResNet50',
                    help='data directory')
# 只保留单倍率数据文件夹参数
parser.add_argument('--data_folder', type=str, default='x20', help='dir under data directory (single scale)')
parser.add_argument('--max_epochs', type=int, default=100,
                    help='maximum number of epochs to train (default: 100)')
parser.add_argument('--lr', type=float, default=1e-5,  # 2e-4
                    help='learning rate (default: 2e-4)')
parser.add_argument('--label_frac', type=float, default=1.0,
                    help='fraction of training labels (default: 1.0)')
parser.add_argument('--reg', type=float, default=2e-5,
                    help='weight decay (default: 1e-5)')
parser.add_argument('--seed', type=int, default=2024,  # 2024
                    help='random seed for reproducible experiment (default: 2024)')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 10)')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--results_dir', default='./results/WiKG/TCGA-NSCLC/PLIP',
                    help='results directory (default: ./results)')
parser.add_argument('--split_dir', type=str,
                    default='/home/tinama/anbohan/Mamba/KMG-Mamba-main/splits/Yifuyuan/task_subtyping_nsclc_100',
                    help='manually specify the set of splits to use')
parser.add_argument('--log_data', action='store_true', default=False, help='log data using tensorboard')
parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
parser.add_argument('--early_stopping', action='store_true', default=True, help='enable early stopping')
parser.add_argument('--opt', type=str, choices=['adam', 'sgd'], default='adam')
parser.add_argument('--drop_out', type=float, default=0.25, help='dropout rate (default: 0.25)')
parser.add_argument('--bag_loss', type=str, choices=['svm', 'ce', 'focal'], default='ce',
                    help='slide-level classification loss function (default: ce)')
# 修改模型类型选项
parser.add_argument('--model_type', type=str, choices=['mil', 'rrt_vmamba'], default='rrt_vmamba',
                    help='model type (default: rrt_vmamba)')
parser.add_argument('--mode', type=str, choices=['path'], default='path',
                    help='Specifies which modalities to use / collate function in dataloader.')
parser.add_argument('--exp_code', type=str, help='experiment code for saving results')
parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small', help='size of model')
parser.add_argument('--task', type=str, default='task_subtyping_nsclc')
parser.add_argument('--subtyping', action='store_true', default=False, help='subtyping problem')

# RRT+VMamba 模型参数
parser.add_argument('--input_dim', type=int, default=512, help='input feature dimension (default: 512 for PLIP)')
parser.add_argument('--mlp_dim', type=int, default=512, help='MLP hidden dimension (default: 512)')
parser.add_argument('--region_num', type=int, default=3, help='number of regions (default: 4)')
parser.add_argument('--n_layers', type=int, default=4, help='number of RRT layers (default: 2)')
parser.add_argument('--n_heads', type=int, default=8, help='number of attention heads (default: 8)')
parser.add_argument('--epeg_k', type=int, default=20, help='EPEG kernel size (default: 15)')
parser.add_argument('--crmsa_k', type=int, default=3, help='CR-MSA kernel size (default: 3)')
parser.add_argument('--vmamba_layers', type=int, default=4, help='number of VMamba layers (default: 1)')
parser.add_argument('--d_state', type=int, default=16, help='VMamba state dimension (default: 16)')

# 保留的其他参数（用于兼容性）
parser.add_argument('--num_gcn_layers', type=int, default=4, help='# of GCN layers to use.')
parser.add_argument('--edge_agg', type=str, default='spatial', help="What edge relationship to use for aggregation.")
parser.add_argument('--resample', type=float, default=0.00, help='Dropping out random patches.')

args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_torch(seed=5):  # default==5
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_torch(args.seed)

encoding_size = args.mlp_dim
settings = {'num_splits': args.k,
            'k_start': args.k_start,
            'k_end': args.k_end,
            'task': args.task,
            'max_epochs': args.max_epochs,
            'results_dir': args.results_dir,
            'lr': args.lr,
            'experiment': args.exp_code,
            'reg': args.reg,
            'label_frac': args.label_frac,
            'bag_loss': args.bag_loss,
            'seed': args.seed,
            'model_type': args.model_type,
            'mode': args.mode,
            'model_size': args.model_size,
            'drop_out': args.drop_out,
            'weighted_sample': args.weighted_sample,
            'opt': args.opt}

# RRT+VMamba 特定设置
if args.model_type == 'rrt_vmamba':
    settings.update({
        'input_dim': args.input_dim,
        'mlp_dim': args.mlp_dim,
        'region_num': args.region_num,
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'epeg_k': args.epeg_k,
        'crmsa_k': args.crmsa_k,
        'vmamba_layers': args.vmamba_layers,
        'd_state': args.d_state,
    })

print('\nLoad Dataset')

# 数据集加载（单倍率）
if args.task == 'task_1_tumor_vs_normal':
    args.n_classes = 2
    data_dir = os.path.join(args.data_root_dir, args.data_folder)
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/CAMELYON_label.csv',
        mode=args.mode,
        data_dir_s=data_dir,  # 单倍率：两个参数都指向同一个目录
        data_dir_l=data_dir,  # 单倍率：两个参数都指向同一个目录
        shuffle=False,
        seed=args.seed,
        print_info=True,
        label_dict={'normal': 0, 'tumor': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_2_tumor_subtyping':
    args.n_classes = 3
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_RCC_subtyping.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'CCRCC': 0, 'PRCC': 1, 'CRCC': 2},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_subtyping':
    args.n_classes = 3
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_RCC_subtyping.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'CCRCC': 0, 'PRCC': 1, 'CRCC': 2},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_subtyping_nsclc':
    args.n_classes = 2
    data_dir = os.path.join(args.data_root_dir, args.data_folder)
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/NSCLC_label.csv',
        mode=args.mode,
        data_dir_s=data_dir,  # 单倍率：两个参数都指向同一个目录
        data_dir_l=data_dir,  # 单倍率：两个参数都指向同一个目录
        shuffle=False,
        print_info=True,
        label_dict={'LUAD': 0, 'LUSC': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_subtyping_brca':
    args.n_classes = 2
    data_dir = os.path.join(args.data_root_dir, args.data_folder)
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/BRCA_label.csv',
        mode=args.mode,
        data_dir_s=data_dir,  # 单倍率：两个参数都指向同一个目录
        data_dir_l=data_dir,  # 单倍率：两个参数都指向同一个目录
        shuffle=False,
        print_info=True,
        label_dict={'IDC': 0, 'ILC': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_CDH1':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_BRCA_CDH1.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'normal': 0, 'CDH1': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_PIK3CA':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_BRCA_PIK3CA.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'normal': 0, 'PIK3CA': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_TP53':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_BRCA_TP53.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'normal': 0, 'TP53': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_GATA3':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_BRCA_GATA3.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'normal': 0, 'GATA3': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_KMT2C':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_BRCA_KMT2C.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'normal': 0, 'KMT2C': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_MAP3K1':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_BRCA_MAP3K1.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'normal': 0, 'MAP3K1': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_gene_mutuation_MSIMSS':
    args.n_classes = 2
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/TCGA_STAD_MSIMSS.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'mss': 0, 'msimut': 1},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_BRIGHT_cls3':
    args.n_classes = 3
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/BRIGHT_subtyping_three.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'Non-cancerous': 0, 'Cancerous': 1, 'Pre-cancerous': 2},
        patient_strat=False,
        ignore=[]
    )

elif args.task == 'task_BRIGHT_cls6':
    args.n_classes = 6
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/BRIGHT_subtyping_six.csv',
        mode=args.mode,
        data_dir=os.path.join(args.data_root_dir, args.data_folder),
        shuffle=False,
        print_info=True,
        label_dict={'PB': 0, 'UDH': 1, 'FEA': 2, 'ADH': 3, 'DCIS': 4, 'IC': 5},
        patient_strat=False,
        ignore=[]
    )

else:
    raise NotImplementedError

# create results directory if necessary
if not os.path.exists(args.results_dir):
    os.makedirs(args.results_dir)
# 提取data_root_dir的最后两部分
data_root_parts = args.data_root_dir.rstrip(os.sep).split(os.sep)
data_root_suffix = '_'.join(data_root_parts[-2:]) if len(data_root_parts) >= 2 else data_root_parts[-1]

# 添加时间戳到结果目录
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed) + '_' + timestamp)

# args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed))
if not os.path.exists(args.results_dir):
    os.makedirs(args.results_dir)

if args.split_dir is None:
    args.split_dir = os.path.join('splits', args.task + '_{}'.format(int(args.label_frac * 100)))
else:
    args.split_dir = os.path.join('splits', args.split_dir)

print('split_dir: ', args.split_dir)
assert os.path.isdir(args.split_dir)

settings.update({'split_dir': args.split_dir})

with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
    print(settings, file=f)
f.close()

print("################# Settings ###################")
for key, val in settings.items():
    print("{}:  {}".format(key, val))


def main(args):
    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    all_test_auc = []
    all_val_auc = []
    all_test_acc = []
    all_val_acc = []
    all_test_f1 = []
    all_fold_time = []  # 新增：记录每个fold的运行时间

    # K-fold Cross-validation
    folds = np.arange(start, end)
    for i in folds:
        seed_torch(args.seed)
        # 利用生成的dataset划分，训练，测试和验证集
        train_dataset, val_dataset, test_dataset = dataset.return_splits(
            from_id=False,
            csv_path='{}/splits_{}.csv'.format(args.split_dir, i)
        )

        datasets = (train_dataset, val_dataset, test_dataset)

        # 调用train函数，现在返回推理时间
        results, test_auc, val_auc, test_acc, val_acc, each_class_acc, test_f1, test_inference_time = train(datasets, i,
                                                                                                            args)

        # 记录纯测试推理时间
        all_fold_time.append(test_inference_time)
        print(f"Fold {i} 纯测试推理时间: {test_inference_time:.4f} 秒")

        all_test_auc.append(test_auc)
        all_val_auc.append(val_auc)
        all_test_f1.append(test_f1)
        all_test_acc.append(test_acc)
        all_val_acc.append(val_acc)

        # write results to pkl
        filename = os.path.join(args.results_dir, 'split_{}_results.pkl'.format(i))
        save_pkl(filename, results)

    # 汇总结果
    final_df = pd.DataFrame({
        'folds': folds,
        'test_auc': all_test_auc,
        'test_acc': all_test_acc,
        'test_f1': all_test_f1,
        'inference_time_sec': all_fold_time  # 纯测试推理时间
    })

    result_df = pd.DataFrame({
        'metric': ['mean', 'std'],
        'test_auc': [np.mean(all_test_auc), np.std(all_test_auc)],
        'test_f1': [np.mean(all_test_f1), np.std(all_test_f1)],
        'test_acc': [np.mean(all_test_acc), np.std(all_test_acc)],
        'inference_time_sec': [np.mean(all_fold_time), np.std(all_fold_time)]  # 纯测试推理时间统计
    })

    # 计算并打印总推理时间
    total_time = np.sum(all_fold_time)
    print(f"\n总测试推理时间: {total_time:.4f} 秒")

    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(folds[0], folds[-1])
        result_name = 'result_partial_{}_{}.csv'.format(folds[0], folds[-1])
    else:
        save_name = 'summary.csv'
        result_name = 'result.csv'

    # Save results
    result_df.to_csv(os.path.join(args.results_dir, result_name), index=False)
    final_df.to_csv(os.path.join(args.results_dir, save_name))

    # 新增：保存时间统计到单独文件
    time_file = os.path.join(args.results_dir, 'inference_time.txt')
    with open(time_file, 'w') as f:
        f.write("=" * 50 + "\n")
        f.write("纯测试推理时间统计\n")
        f.write("=" * 50 + "\n")
        for idx, t in enumerate(all_fold_time):
            f.write(f"Fold {folds[idx]}: {t:.4f} 秒\n")
        f.write("-" * 50 + "\n")
        f.write(f"平均推理时间: {np.mean(all_fold_time):.4f} 秒\n")
        f.write(f"标准差: {np.std(all_fold_time):.4f} 秒\n")
        f.write(f"总推理时间: {total_time:.4f} 秒\n")
        f.write("=" * 50 + "\n")
    print(f"推理时间统计已保存到: {time_file}")

    print("\n" + "=" * 50)
    print("Final Results:")
    print(result_df)
    print("=" * 50)


if __name__ == "__main__":
    results = main(args)
    print("finished!")
    print("end script")