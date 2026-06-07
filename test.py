import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import build_output_dir, get_cfg_defaults
from data.dataset import build_test_dataset, build_train_dataset, custom_collate_fn
from logger import Logger
from models.build_model import build_model


matplotlib.use("Agg")
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True


def _load_torch_file(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _to_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _load_model_weights(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
        return checkpoint
    if isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
        return {"raw_state_dict": True}
    raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")


def _build_loader(cfg, overfitting=False):
    if overfitting:
        dataset = build_train_dataset(
            cfg,
            return_dates=True,
            oversample_ratio=0.0,
            include_extreme=False,
        )
        split_name = "train"
        data_dir = cfg.DATA.TRAIN_DIR
    else:
        dataset = build_test_dataset(cfg, return_dates=True)
        split_name = "test"
        data_dir = cfg.DATA.TEST_DIR

    num_workers_actual = min(cfg.TRAINER.NUM_WORKERS, cfg.TEST.NUM_WORKERS_CAP)
    dl_kwargs = dict(
        batch_size=cfg.TEST.BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers_actual,
        persistent_workers=False,
        collate_fn=custom_collate_fn,
        pin_memory=cfg.TRAINER.PIN_MEMORY and torch.cuda.is_available(),
    )
    if num_workers_actual > 0:
        dl_kwargs["prefetch_factor"] = cfg.TRAINER.PREFETCH_FACTOR
    return DataLoader(dataset, **dl_kwargs), split_name, data_dir


def _save_prediction_tables(output_base, checkpoint_name, dates, predictions, labels, mean_target, std_target):
    plot_data_dir = os.path.join(output_base, "plot_data")
    os.makedirs(plot_data_dir, exist_ok=True)

    for day_idx in range(3):
        day_predictions = predictions[:, day_idx] * std_target + mean_target
        day_labels = labels[:, day_idx] * std_target + mean_target
        data = np.column_stack((dates, day_predictions, day_labels))
        out_path = os.path.join(
            plot_data_dir,
            f"{checkpoint_name}_predictions_labels_day{day_idx + 1}.txt",
        )
        np.savetxt(
            out_path,
            data,
            delimiter="\t",
            header="date\tpredictions\tlabels",
            comments="",
            fmt="%s",
        )


def _save_rmse_file(output_base, checkpoint_name, predictions, labels, mean_target, std_target):
    rmse_dir = os.path.join(output_base, "rmse")
    os.makedirs(rmse_dir, exist_ok=True)

    rmses = []
    for day_idx in range(3):
        pred_phys = predictions[:, day_idx] * std_target + mean_target
        label_phys = labels[:, day_idx] * std_target + mean_target
        rmse = float(np.sqrt(np.mean((pred_phys - label_phys) ** 2)))
        rmses.append(rmse)

    with open(os.path.join(rmse_dir, f"{checkpoint_name}_RMSE.txt"), "w", encoding="utf-8") as file:
        for rmse in rmses:
            file.write(f"{rmse}\n")

    return rmses


def _format_split_label(split_name):
    if split_name == "train":
        return "Train set"
    if split_name == "test":
        return "Test set"
    return f"{split_name} set"


def _get_day_colors():
    return ["#001F5B", "#4F81BD", "#9CC3E6"]


def _save_plots(output_base, checkpoint_name, dates, predictions, labels, mean_target, std_target, split_name):
    results_dir = os.path.join(output_base, "results")
    os.makedirs(results_dir, exist_ok=True)
    split_label = _format_split_label(split_name)
    day_colors = _get_day_colors()

    pred_phys = predictions * std_target + mean_target
    label_phys = labels * std_target + mean_target

    x_values = np.arange(len(dates))
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    for day_idx in range(3):
        axes[day_idx].plot(x_values, label_phys[:, day_idx], label="Observed", linestyle="-", marker=".", color="dimgray")
        axes[day_idx].plot(x_values, pred_phys[:, day_idx], label="Predicted", marker=".", color=day_colors[day_idx])
        axes[day_idx].set_title(f"Day {day_idx + 1} Predictions vs Labels ({split_label})")
        axes[day_idx].set_ylabel("Value")
        axes[day_idx].grid(True)
    axes[-1].set_xlabel("Sample index")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{checkpoint_name}_predictions.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 10))
    for day_idx, color in enumerate(day_colors):
        ax.scatter(
            label_phys[:, day_idx],
            pred_phys[:, day_idx],
            color=color,
            alpha=0.7,
            label=f"Day {day_idx + 1}",
        )
    max_value = float(np.ceil(np.max(label_phys)))
    ax.plot([0, max_value + 2], [0, max_value + 2], color="red", linestyle="--", linewidth=2, label="Perfect prediction")
    ax.set_xlim(0, max_value + 2)
    ax.set_ylim(0, max_value + 2)
    ax.set_title(f"Model Predictions vs Actual Values ({split_label})")
    ax.set_xlabel("Observed values")
    ax.set_ylabel("Predicted values")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{checkpoint_name}_scatter.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", default="", metavar="FILE", help="Path to YAML config.", type=str)
    parser.add_argument("--model-weights", required=True, metavar="FILE", help="Path to model checkpoint.", type=str)
    parser.add_argument(
        "--overfitting",
        action="store_true",
        help="Evaluate the checkpoint on the training dataset instead of the test dataset.",
    )
    parser.add_argument(
        "opts",
        help='Override config options using "PATH.KEY VALUE" pairs.',
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    cfg = get_cfg_defaults()
    if args.config_file:
        cfg.merge_from_file(args.config_file)
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.freeze()

    checkpoint_name = os.path.splitext(os.path.basename(args.model_weights))[0]
    output_subdir = "overfitting" if args.overfitting else "testing"
    output_base = os.path.join(build_output_dir(cfg), output_subdir, checkpoint_name)
    os.makedirs(output_base, exist_ok=True)
    logger = Logger(output_base, log_time=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.MSELoss()
    data_loader, split_name, data_dir = _build_loader(cfg, overfitting=args.overfitting)
    model = build_model(cfg).to(device)
    _load_model_weights(model, args.model_weights)
    model.eval()

    mean_std_path = os.path.join(cfg.DATA.MEANSTD_DIR, f"{cfg.DATA.STATION}_mean_std.pt")
    mean_std = _load_torch_file(mean_std_path)
    target_key = cfg.DATA.TARGET_MEANSTD_KEY
    mean_target = _to_float(mean_std[target_key]["mean"])
    std_target = _to_float(mean_std[target_key]["std"])

    logger.log(f"Testing checkpoint: {args.model_weights}")
    logger.log(f"Testing output directory: {output_base}")
    logger.log(f"Testing split: {split_name}")
    logger.log(f"Testing data folder: {data_dir}")
    logger.log(f"Samples: {len(data_loader.dataset)}")

    all_predictions = []
    all_labels = []
    all_dates = []
    test_losses = []

    with torch.no_grad():
        for batch_idx, (inputs, labels, dates) in enumerate(data_loader):
            inputs = [tensor.to(device, non_blocking=True) for tensor in inputs]
            labels = labels.to(device, non_blocking=True)
            outputs = model(*inputs)
            loss = criterion(outputs, labels)

            test_losses.append(float(loss.item()))
            all_predictions.append(outputs.cpu())
            all_labels.append(labels.cpu())
            all_dates.extend(dates)

            if batch_idx % 5 == 0:
                logger.log(f"Batch {batch_idx}: test loss {loss.item():.6f}")

            if cfg.TRAINER.EMPTY_CUDA_CACHE and torch.cuda.is_available():
                torch.cuda.empty_cache()

    predictions = torch.cat(all_predictions).numpy()
    labels = torch.cat(all_labels).numpy()
    avg_test_loss = float(np.mean(test_losses))
    rmses = _save_rmse_file(output_base, checkpoint_name, predictions, labels, mean_target, std_target)
    _save_prediction_tables(output_base, checkpoint_name, all_dates, predictions, labels, mean_target, std_target)
    if cfg.TEST.SAVE_PLOTS:
        _save_plots(output_base, checkpoint_name, all_dates, predictions, labels, mean_target, std_target, split_name)

    with open(os.path.join(output_base, "metrics.txt"), "w", encoding="utf-8") as file:
        file.write(f"avg_test_loss={avg_test_loss}\n")
        file.write(f"rmse_day1={rmses[0]}\n")
        file.write(f"rmse_day2={rmses[1]}\n")
        file.write(f"rmse_day3={rmses[2]}\n")

    logger.log(f"Average test loss: {avg_test_loss:.6f}")
    logger.log(f"RMSE day 1: {rmses[0]:.6f}")
    logger.log(f"RMSE day 2: {rmses[1]:.6f}")
    logger.log(f"RMSE day 3: {rmses[2]:.6f}")
