import argparse


def parse_args():
    # Training settings
    parser = argparse.ArgumentParser(description="configurations for response prediction")
    parser.add_argument("--excel_file", type=str, help="path to csv file")
    parser.add_argument("--folder", type=str, default="plip", help="path to features folder")

    # Checkpoint + Misc. Pathing Parameters
    parser.add_argument("--seed", type=int, default=1, help="random seed for reproducible experiment (default: 1)")
    parser.add_argument("--log_data", action="store_true", default=True, help="log data using tensorboard")
    parser.add_argument("--evaluate", action="store_true", dest="evaluate", help="evaluate model on test set")
    parser.add_argument("--resume", type=str, default="", metavar="PATH",
                        help="path to latest checkpoint (default: none)")

    # Model Parameters.
    parser.add_argument("--model", type=str, default="meanmil", help="type of model (default: meanmil)")

    # Optimizer Parameters + Survival Loss Function
    parser.add_argument("--optimizer", type=str, choices=["SGD", "Adam", "AdamW", "RAdam", "PlainRAdam", "Lookahead"],
                        default="Adam")
    parser.add_argument("--scheduler", type=str, choices=["None", "exp", "step", "plateau", "cosine"], default="cosine")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--num_epoch", type=int, default=20, help="maximum number of epochs to train (default: 20)")
    parser.add_argument("--lr", type=float, default=2e-4, help="learning rate (default: 0.0001)")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="weight decay")
    parser.add_argument("--loss", type=str, default="nll_surv",
                        help="slide-level classification loss function (default: ce)")

    # RRTMIL
    parser.add_argument("--epeg_k", type=int, default=15, help="kernel size for epeg")
    parser.add_argument("--crmsa_k", type=int, default=3, help="kernel size for cr-msa")

    # Cross-validation parameters (新增)
    parser.add_argument("--k", type=int, default=10, help="number of folds for cross-validation (default: 10)")
    parser.add_argument("--k_start", type=int, default=-1, help="start fold (default: -1, starts from 0)")
    parser.add_argument("--k_end", type=int, default=-1, help="end fold (default: -1, ends at k)")

    # VMamba parameters (新增，用于RRTMIL_VMAMBA模型)
    parser.add_argument("--vmamba_layers", type=int, default=4, help="number of VMamba layers (default: 4)")
    parser.add_argument("--d_state", type=int, default=16, help="VMamba state dimension (default: 16)")
    parser.add_argument("--region_num", type=int, default=4, help="number of regions (default: 4)")

    args = parser.parse_args()
    return args