import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import build_output_dir, build_run_folder_name, get_cfg_defaults
from data.dataset import build_train_dataset, build_validation_dataset
from logger import Logger
from models.build_model import build_model


torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


def _import_wandb_client():
    import importlib

    script_dir = os.path.normpath(os.path.abspath(os.path.dirname(__file__)))
    to_remove = [
        p
        for p in sys.path
        if (os.path.normpath(os.path.abspath(p)) if p else os.path.normpath(os.getcwd())) == script_dir
    ]
    for p in to_remove:
        while p in sys.path:
            sys.path.remove(p)
    try:
        return importlib.import_module("wandb")
    finally:
        for p in reversed(to_remove):
            if p not in sys.path:
                sys.path.insert(0, p)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.output_dir = build_output_dir(cfg)
        self.models_dir = os.path.join(self.output_dir, "models")
        self.losses_dir = os.path.join(self.output_dir, "losses")
        self.best_epoch_dir = os.path.join(self.output_dir, "best_epoch")
        self.initialize_output_dir()

        self.logger = Logger(self.output_dir, log_time=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(cfg).to(self.device)
        self.num_parameters = sum(parameter.numel() for parameter in self.model.parameters())
        self.num_trainable_parameters = sum(
            parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad
        )
        self.criterion = self.build_loss_fn(cfg)
        self.optimizer = self.build_optimizer(cfg)
        self.train_loader = self.build_train_loader(cfg)
        self.validation_loader = self.build_validation_loader(cfg)

        self.best_avg_validation_loss = float("inf")
        self.best_max_validation_loss = float("inf")
        self.best_avg_epoch = -1
        self.best_max_epoch = -1
        self.avg_train_losses = []
        self.batch_train_losses = []
        self.avg_validation_losses = []
        self.batch_validation_losses = []

        self.wandb = self.setup_wandb(cfg)

    def initialize_output_dir(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.losses_dir, exist_ok=True)
        os.makedirs(self.best_epoch_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, "config.yaml"), "w", encoding="utf-8") as file:
            file.write(self.cfg.dump())

    def build_loss_fn(self, cfg):
        if cfg.LOSS.TYPE.lower() != "mse":
            raise NotImplementedError(f"Unsupported loss: {cfg.LOSS.TYPE}")
        return nn.MSELoss()

    def build_optimizer(self, cfg):
        if cfg.OPTIMIZER.TYPE.lower() != "adamw":
            raise NotImplementedError(f"Unsupported optimizer: {cfg.OPTIMIZER.TYPE}")
        return optim.AdamW(
            self.model.parameters(),
            lr=cfg.OPTIMIZER.LR,
            weight_decay=cfg.OPTIMIZER.WEIGHT_DECAY,
        )

    def build_train_loader(self, cfg):
        dataset = build_train_dataset(cfg)
        num_workers_actual = min(cfg.TRAINER.NUM_WORKERS, cfg.TRAINER.TRAIN_NUM_WORKERS_CAP)
        dl_kwargs = dict(
            batch_size=cfg.TRAINER.BATCH_SIZE,
            shuffle=True,
            num_workers=num_workers_actual,
            drop_last=cfg.TRAINER.DROP_LAST_TRAIN,
            persistent_workers=True if num_workers_actual > 0 else False,
            pin_memory=cfg.TRAINER.PIN_MEMORY and torch.cuda.is_available(),
        )
        if num_workers_actual > 0:
            dl_kwargs["prefetch_factor"] = cfg.TRAINER.PREFETCH_FACTOR
        return DataLoader(dataset, **dl_kwargs)

    def build_validation_loader(self, cfg):
        dataset = build_validation_dataset(cfg)
        num_workers_actual = min(cfg.TRAINER.NUM_WORKERS, cfg.VALIDATION.NUM_WORKERS_CAP)
        dl_kwargs = dict(
            batch_size=cfg.VALIDATION.BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers_actual,
            drop_last=False,
            persistent_workers=True if num_workers_actual > 0 else False,
            pin_memory=cfg.TRAINER.PIN_MEMORY and torch.cuda.is_available(),
        )
        if num_workers_actual > 0:
            dl_kwargs["prefetch_factor"] = cfg.TRAINER.PREFETCH_FACTOR
        return DataLoader(dataset, **dl_kwargs)

    def _default_run_name(self):
        return build_run_folder_name(self.cfg)

    def setup_wandb(self, cfg):
        if not cfg.WANDB.ENABLED:
            return None

        try:
            wandb = _import_wandb_client()
        except ImportError:
            self.logger.log("wandb not installed; continuing without W&B.")
            return None

        try:
            if cfg.WANDB.API_KEY:
                wandb.login(key=cfg.WANDB.API_KEY)
            wandb.init(
                project=cfg.WANDB.PROJECT,
                entity=cfg.WANDB.ENTITY if cfg.WANDB.ENTITY else None,
                name=cfg.WANDB.RUN_NAME if cfg.WANDB.RUN_NAME else self._default_run_name(),
                config={
                    "station": cfg.DATA.STATION,
                    "model": cfg.MODEL.NAME,
                    "learning_rate": cfg.OPTIMIZER.LR,
                    "batch_size": cfg.TRAINER.BATCH_SIZE,
                    "epochs": cfg.TRAINER.EPOCHS,
                    "oversample_ratio": cfg.TRAINER.OVERSAMPLE_RATIO,
                    "which_part": cfg.TRAINER.WHICH_PART,
                    "version": cfg.TRAINER.VERSION,
                    "num_parameters": self.num_parameters,
                    "num_trainable_parameters": self.num_trainable_parameters,
                },
            )
            return wandb
        except Exception as exc:
            self.logger.log(f"wandb.init failed ({exc}); continuing without W&B.")
            return None

    def _move_batch_to_device(self, inputs, labels):
        inputs = [tensor.to(self.device, non_blocking=True) for tensor in inputs]
        labels = labels.to(self.device, non_blocking=True)
        return inputs, labels

    def validate(self):
        self.model.eval()
        validation_losses = []

        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(self.validation_loader):
                inputs, labels = self._move_batch_to_device(inputs, labels)
                outputs = self.model(*inputs)
                loss = self.criterion(outputs, labels)
                validation_losses.append(float(loss.item()))

                if batch_idx % 5 == 0:
                    self.logger.log(f"Validation batch {batch_idx}: validation loss {loss.item():.6f}")

        avg_loss = float(np.mean(validation_losses))
        max_batch_loss = float(np.max(validation_losses))
        return {
            "avg_loss": avg_loss,
            "max_batch_loss": max_batch_loss,
            "batch_losses": validation_losses,
        }

    def save_checkpoint(self, file_name, epoch, extra_metrics=None):
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "cfg": self.cfg.dump(),
        }
        if extra_metrics is not None:
            state["metrics"] = extra_metrics
        torch.save(state, os.path.join(self.models_dir, file_name))

    def save_histories(self):
        with open(os.path.join(self.losses_dir, "train_loss.txt"), "w", encoding="utf-8") as file:
            for loss in self.avg_train_losses:
                file.write(f"{loss}\n")

        with open(os.path.join(self.losses_dir, "batch_train_loss.txt"), "w", encoding="utf-8") as file:
            for epoch_idx, losses in enumerate(self.batch_train_losses):
                file.write(f"Epoch {epoch_idx}: {', '.join(map(str, losses))}\n")

        with open(os.path.join(self.losses_dir, "validation_loss.txt"), "w", encoding="utf-8") as file:
            for loss in self.avg_validation_losses:
                file.write(f"{loss}\n")

        with open(os.path.join(self.losses_dir, "batch_validation_loss.txt"), "w", encoding="utf-8") as file:
            for epoch_idx, losses in enumerate(self.batch_validation_losses):
                file.write(f"Epoch {epoch_idx}: {', '.join(map(str, losses))}\n")

    def save_best_epoch_files(self):
        with open(
            os.path.join(self.best_epoch_dir, "best_avg_validation_loss_epoch.txt"),
            "w",
            encoding="utf-8",
        ) as file:
            file.write(f"Best avg validation epoch: {self.best_avg_epoch}\n")

        with open(
            os.path.join(self.best_epoch_dir, "best_max_validation_loss_epoch.txt"),
            "w",
            encoding="utf-8",
        ) as file:
            file.write(f"Best max-validation-loss epoch: {self.best_max_epoch}\n")

    def train(self):
        self.logger.log(f"Training on device: {self.device}")
        self.logger.log(f"Run output directory: {self.output_dir}")
        self.logger.log(f"Number of parameters (total): {self.num_parameters}")
        self.logger.log(f"Number of parameters (trainable): {self.num_trainable_parameters}")
        self.logger.log(f"Train samples: {len(self.train_loader.dataset)}")
        self.logger.log(f"Validation samples: {len(self.validation_loader.dataset)}")
        self.logger.log(f"W&B logging: {'enabled' if self.wandb is not None else 'disabled'}")

        for epoch in range(self.cfg.TRAINER.EPOCHS):
            epoch_start_time = time.time()
            self.model.train()
            train_losses = []
            first_batch_started = None
            data_loading_start = time.time()

            for batch_idx, (inputs, labels) in enumerate(self.train_loader):
                if batch_idx == 0:
                    first_batch_started = time.time()
                    self.logger.log(
                        f"Epoch {epoch}: first batch loaded in {first_batch_started - data_loading_start:.2f}s"
                    )

                inputs, labels = self._move_batch_to_device(inputs, labels)

                if self.cfg.TRAINER.EMPTY_CUDA_CACHE and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.model(*inputs)
                train_loss = self.criterion(outputs, labels)
                train_loss.backward()
                self.optimizer.step()
                train_losses.append(float(train_loss.item()))

                if (
                    self.cfg.TRAINER.EMPTY_CUDA_CACHE
                    and torch.cuda.is_available()
                    and batch_idx % self.cfg.TRAINER.EMPTY_CUDA_CACHE_EVERY == 0
                ):
                    torch.cuda.empty_cache()

                if batch_idx % self.cfg.TRAINER.LOG_INTERVAL == 0:
                    batch_time = time.time() - first_batch_started if first_batch_started is not None else 0.0
                    first_batch_started = time.time()
                    self.logger.log(
                        f"Epoch {epoch}, batch {batch_idx}: train loss {train_loss.item():.6f}, "
                        f"batch time {batch_time:.3f}s"
                    )

            avg_train_loss = float(np.mean(train_losses))
            validation_stats = self.validate()
            epoch_time = time.time() - epoch_start_time

            self.avg_train_losses.append(avg_train_loss)
            self.batch_train_losses.append(train_losses.copy())
            self.avg_validation_losses.append(validation_stats["avg_loss"])
            self.batch_validation_losses.append(validation_stats["batch_losses"])

            self.logger.log(
                f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, "
                f"validation_loss={validation_stats['avg_loss']:.6f}, "
                f"validation_max_batch_loss={validation_stats['max_batch_loss']:.6f}, "
                f"time={epoch_time:.2f}s"
            )

            if self.wandb is not None:
                self.wandb.log(
                    {
                        "epoch": epoch,
                        "train_loss": avg_train_loss,
                        "validation_loss": validation_stats["avg_loss"],
                        "validation_max_batch_loss": validation_stats["max_batch_loss"],
                        "epoch_time": epoch_time,
                    },
                    step=epoch,
                )

            if validation_stats["avg_loss"] < self.best_avg_validation_loss:
                self.best_avg_validation_loss = validation_stats["avg_loss"]
                self.best_avg_epoch = epoch
                self.save_checkpoint(
                    "model_best_avg_validation_loss.pth",
                    epoch=epoch,
                    extra_metrics={"validation_loss": validation_stats["avg_loss"]},
                )

            if validation_stats["max_batch_loss"] < self.best_max_validation_loss:
                self.best_max_validation_loss = validation_stats["max_batch_loss"]
                self.best_max_epoch = epoch
                self.save_checkpoint(
                    "model_best_max_validation_loss.pth",
                    epoch=epoch,
                    extra_metrics={"validation_max_batch_loss": validation_stats["max_batch_loss"]},
                )

            if (
                self.cfg.TRAINER.CHECKPOINT_INTERVAL_EPOCHS > 0
                and (epoch + 1) % self.cfg.TRAINER.CHECKPOINT_INTERVAL_EPOCHS == 0
            ):
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1:03d}.pth", epoch=epoch)

            self.save_checkpoint(
                "model_last_epoch.pth",
                epoch=epoch,
                extra_metrics={
                    "train_loss": avg_train_loss,
                    "validation_loss": validation_stats["avg_loss"],
                    "validation_max_batch_loss": validation_stats["max_batch_loss"],
                },
            )
            self.save_histories()
            self.save_best_epoch_files()

        if self.wandb is not None:
            self.wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", default="", metavar="FILE", help="Path to YAML config.", type=str)
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument(
        "--wandb",
        dest="wandb_override",
        action="store_const",
        const=True,
        default=None,
        help="Force-enable Weights & Biases logging (overrides WANDB.ENABLED in the config).",
    )
    wandb_group.add_argument(
        "--no-wandb",
        dest="wandb_override",
        action="store_const",
        const=False,
        help="Disable Weights & Biases logging (overrides WANDB.ENABLED in the config).",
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
    if args.wandb_override is not None:
        cfg.WANDB.ENABLED = args.wandb_override
    cfg.freeze()

    trainer = Trainer(cfg)
    trainer.train()
