import os
import time

from datasets.TCGA_Survival import TCGA_Survival

from utils.options import parse_args
from utils.util import set_seed
from utils.loss import define_loss
from utils.optimizer import define_optimizer
from utils.scheduler import define_scheduler
from utils.util import CV_Meter

from torch.utils.data import DataLoader, SubsetRandomSampler

import pandas as pd
import numpy as np


def main(args):
    # set random seed for reproduction
    set_seed(args.seed)

    # 处理k_start和k_end参数
    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    # create results directory
    if args.evaluate:
        results_dir = args.resume
    elif args.model == "RRTMIL":
        results_dir = "./results/{dataset}/[{model}]-[{epeg_k}]-[{crmsa_k}]-[{folder}]-[{time}]".format(
            dataset=args.excel_file.split("/")[-1].split(".")[0],
            model=args.model,
            epeg_k=args.epeg_k,
            crmsa_k=args.crmsa_k,
            folder=args.folder,
            time=time.strftime("%Y-%m-%d]-[%H-%M-%S"),
        )
    elif args.model == "RRTMIL_VMAMBA":
        # 为新的RRTMIL+VMamba模型创建目录
        results_dir = "./results/{dataset}/[{model}]-[{vmamba_layers}]-[{epeg_k}]-[{crmsa_k}]-[{folder}]-[{time}]".format(
            dataset=args.excel_file.split("/")[-1].split(".")[0],
            model=args.model,
            vmamba_layers=getattr(args, 'vmamba_layers', 4),
            epeg_k=args.epeg_k,
            crmsa_k=args.crmsa_k,
            folder=args.folder,
            time=time.strftime("%Y-%m-%d]-[%H-%M-%S"),
        )
    elif "IBMIL" in args.model:
        results_dir = "./results/{dataset}/[{model}]-[{k}]-[{folder}]-[{time}]".format(
            dataset=args.excel_file.split("/")[-1].split(".")[0],
            model=args.model,
            k=args.epeg_k,
            folder=args.folder,
            time=time.strftime("%Y-%m-%d]-[%H-%M-%S"),
        )
    else:
        results_dir = "./results/{dataset}/[{model}]-[{folder}]-[{time}]".format(
            dataset=args.excel_file.split("/")[-1].split(".")[0],
            model=args.model,
            folder=args.folder,
            time=time.strftime("%Y-%m-%d]-[%H-%M-%S"),
        )
    print(results_dir)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    # define dataset
    args.num_classes = 4
    if args.folder == "plip":
        args.n_features = 512
    elif args.folder == "resnet50":
        args.n_features = 1024
    else:
        raise NotImplementedError("folder [{}] is not implemented".format(args.folder))
    dataset = TCGA_Survival(excel_file=args.excel_file, folder=args.folder, n_folds=args.k)

    # 10-fold cross validation (可通过args.k修改折数)
    meter = CV_Meter(fold=args.k)

    # 记录每个fold的结果
    all_cindex = []
    all_epochs = []
    folds = np.arange(start, end)

    # start K-fold CV evaluation
    for fold in folds:
        print(f"\n{'=' * 50}")
        print(f"Starting Fold {fold}/{args.k - 1}")
        print(f"{'=' * 50}")

        # 重新设置随机种子保证可复现
        set_seed(args.seed)

        # get split
        train_split, val_split = dataset.get_split(fold)
        train_loader = DataLoader(dataset, batch_size=1, num_workers=4, pin_memory=True,
                                  sampler=SubsetRandomSampler(train_split))
        val_loader = DataLoader(dataset, batch_size=1, num_workers=4, pin_memory=True,
                                sampler=SubsetRandomSampler(val_split))

        # build model, criterion, optimizer, schedular
        #################################################
        # Unimodal: WSI
        if args.model == "IBMIL":
            # from models.IBMIL.network import TransMIL
            from models.IBMIL.network import Attention
            from models.IBMIL.engine import Engine

            confounder_path = "models/IBMIL/datasets_deconf/{}/{}/fold_{}".format(
                args.excel_file.split("/")[-1].split(".")[0].split("_")[0], args.folder, fold)
            # model = TransMIL(n_classes=args.n_features, input_size=args.n_features, confounder_path=confounder_path, k=args.epeg_k)
            model = Attention(in_size=args.n_features, out_size=args.num_classes, confounder_path=confounder_path,
                              confounder_learn=True, k=args.epeg_k)
            engine = Engine(args, results_dir, fold)
        elif args.model == "DSMIL":
            from models.DSMIL.network import MILNet
            from models.DSMIL.engine import Engine

            model = MILNet(n_classes=args.num_classes, input_dim=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "MeanMIL":
            from models.Mean_Max.network import MeanMIL
            from models.Mean_Max.engine import Engine

            model = MeanMIL(n_classes=args.num_classes, dropout=True, act="relu", n_features=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "MaxMIL":
            from models.Mean_Max.network import MaxMIL
            from models.Mean_Max.engine import Engine

            model = MaxMIL(n_classes=args.num_classes, dropout=True, act="relu", n_features=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "AttMIL":
            from models.AttMIL.network import DAttention
            from models.AttMIL.engine import Engine

            model = DAttention(n_classes=args.num_classes, dropout=0.25, act="relu", n_features=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "CLAM_SB":
            from models.CLAM.network import CLAM_SB
            from models.CLAM.engine import Engine

            model = CLAM_SB(n_classes=args.num_classes, n_features=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "CLAM_MB":
            from models.CLAM.network import CLAM_MB
            from models.CLAM.engine import Engine

            model = CLAM_MB(n_classes=args.num_classes, n_features=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "TransMIL":
            from models.TransMIL.network import TransMIL
            from models.TransMIL.engine import Engine

            model = TransMIL(n_classes=args.num_classes, dropout=0.25, act="relu", n_features=args.n_features)
            engine = Engine(args, results_dir, fold)
        elif args.model == "RRTMIL":
            # 原始RRTMIL模型
            from models.RRTMIL.network import RRT
            from models.RRTMIL.engine import Engine

            model = RRT(n_classes=args.num_classes, epeg_k=args.epeg_k, crmsa_k=args.crmsa_k, input_dim=args.n_features,
                        region_num=16)
            engine = Engine(args, results_dir, fold)
        elif args.model == "RRTMIL_VMAMBA":
            # 新的RRTMIL+VMamba模型
            from models.RRTMIL_VMAMBA.rrt import RRTMIL
            from models.RRTMIL_VMAMBA.engine import Engine

            # 获取VMamba相关参数
            vmamba_layers = getattr(args, 'vmamba_layers', 3)
            d_state = getattr(args, 'd_state', 16)
            region_num = getattr(args, 'region_num', 4)

            model = RRTMIL(
                input_dim=args.n_features,
                mlp_dim=512,
                n_classes=args.num_classes,
                epeg_k=args.epeg_k,
                crmsa_k=args.crmsa_k,
                region_num=region_num,
                vmamba_layers=vmamba_layers,
                d_state=d_state,
                dropout=0.25,
                trans_dropout=0.1
            )
            engine = Engine(args, results_dir, fold)
        elif args.model == "DTFD":
            from models.DTFD.network import DTFD
            from models.DTFD.engine import Engine

            model = DTFD(1e-5, 1e-5, 100, input_dim=args.n_features, n_classes=args.num_classes,
                         criterion=define_loss(args))
            engine = Engine(args, results_dir, fold)
        elif args.model == "MHIM-MIL":
            from models.MHIM.network import MHIM_MIL
            from models.MHIM.engine import Engine

            teacher_init_path = None
            model_param = {
                "num_epoch": args.num_epoch,
                "niter_per_ep": len(train_loader),
                "input_dim": args.n_features,
                "mlp_dim": 512,
                "n_classes": args.num_classes,
                "mask_ratio": 0.7,
                "mask_ratio_l": 0.2,
                "mask_ratio_h": 0.02,
                "baseline": "attn",
                "teacher_init": teacher_init_path,
            }
            model = MHIM_MIL(**model_param)
            engine = Engine(args, results_dir, fold)
        else:
            raise NotImplementedError("model [{}] is not implemented".format(args.model))
        print("[model] trained model: ", args.model)
        criterion = define_loss(args)
        print("[model] loss function: ", args.loss)
        optimizer = define_optimizer(args, model)
        print("[model] optimizer: ", args.optimizer)
        scheduler = define_scheduler(args, optimizer)
        print("[model] scheduler: ", args.scheduler)
        # start training
        score, epoch = engine.learning(model, train_loader, val_loader, criterion, optimizer, scheduler)
        meter.updata(score, epoch)

        # 记录每折的结果
        all_cindex.append(score)
        all_epochs.append(epoch)
        print(f"Fold {fold} - C-Index: {score:.4f}, Best Epoch: {epoch}")

    # 保存每折详细结果
    final_df = pd.DataFrame({
        'folds': folds,
        'c_index': all_cindex,
        'best_epoch': all_epochs
    })

    # 汇总统计结果
    result_df = pd.DataFrame({
        'metric': ['mean', 'std'],
        'c_index': [np.mean(all_cindex), np.std(all_cindex)],
        'best_epoch': [np.mean(all_epochs), np.std(all_epochs)]
    })

    # 根据是否完整运行所有折来命名文件
    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(folds[0], folds[-1])
        result_name = 'result_partial_{}_{}.csv'.format(folds[0], folds[-1])
    else:
        save_name = 'summary.csv'
        result_name = 'result.csv'

    # 保存结果
    result_df.to_csv(os.path.join(results_dir, result_name), index=False)
    final_df.to_csv(os.path.join(results_dir, save_name), index=False)

    # 同时使用原有的meter保存方式
    csv_path = os.path.join(results_dir, "results_{}.csv".format(args.model))
    meter.save(csv_path)

    # 打印最终结果
    print("\n" + "=" * 50)
    print("Final Results ({}-Fold Cross Validation):".format(args.k))
    print("=" * 50)
    print(result_df)
    print("=" * 50)
    print(f"\nMean C-Index: {np.mean(all_cindex):.4f} ± {np.std(all_cindex):.4f}")


if __name__ == "__main__":
    args = parse_args()
    results = main(args)
    print("finished!")