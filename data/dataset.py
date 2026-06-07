import os
import re

import torch
from torch.utils.data import Dataset


def extract_file_date_from_path(file_path):
    filename = os.path.basename(file_path)
    match = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
    return match.group(1) if match else filename.replace(".pt", "")


def custom_collate_fn(batch):
    inputs_list, targets, dates = zip(*batch)
    batched_inputs = []
    for i in range(len(inputs_list[0])):
        batched_inputs.append(torch.stack([sample[i] for sample in inputs_list], dim=0))
    batched_targets = torch.stack(targets, dim=0)
    return batched_inputs, batched_targets, list(dates)


class HFNetDataset(Dataset):
    def __init__(self, data_dir, extreme_dir=None, oversample_ratio=0.0, return_dates=False):
        self.data_file_paths = sorted(
            [
                os.path.join(data_dir, filename)
                for filename in os.listdir(data_dir)
                if filename.endswith(".pt")
            ]
        )
        self.extreme_file_paths = []
        if extreme_dir and os.path.isdir(extreme_dir):
            self.extreme_file_paths = sorted(
                [
                    os.path.join(extreme_dir, filename)
                    for filename in os.listdir(extreme_dir)
                    if filename.endswith(".pt")
                ]
            )
        self.oversample_ratio = oversample_ratio
        self.return_dates = return_dates

    def __len__(self):
        return len(self.data_file_paths)

    def _load_pt(self, file_path):
        try:
            return torch.load(file_path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(file_path, map_location="cpu")

    def _select_file_path(self, idx):
        if self.oversample_ratio > 0 and self.extreme_file_paths:
            if torch.rand(1).item() <= self.oversample_ratio:
                random_idx = torch.randint(0, len(self.extreme_file_paths), (1,)).item()
                return self.extreme_file_paths[random_idx]
        return self.data_file_paths[idx]

    def __getitem__(self, idx):
        file_path = self._select_file_path(idx)
        data = self._load_pt(file_path)

        sample = {
            "rh": data["rh"].float().detach().clone().contiguous(),
            "u": data["u"].float().detach().clone().contiguous(),
            "v": data["v"].float().detach().clone().contiguous(),
            "Ri": data["Ri"].float().detach().clone().contiguous(),
            "t": data["t"].float().detach().clone().contiguous(),
            "msl": data["msl"].float().detach().clone().contiguous(),
            "z": data["z"].float().detach().clone().contiguous(),
            "sshhf_input": data["sshhf_input"].float().detach().clone().contiguous(),
            "sshhf_spectrum": data["sshhf_spectrum"].float().detach().clone().contiguous(),
        }
        target = data["sshhf_target_maxabs"].float().detach().clone().contiguous()

        inputs = [
            sample["rh"],
            sample["u"],
            sample["v"],
            sample["Ri"],
            sample["t"],
            sample["msl"],
            sample["z"],
            sample["sshhf_input"],
            sample["sshhf_spectrum"],
        ]
        if self.return_dates:
            return inputs, target, extract_file_date_from_path(file_path)
        return inputs, target


def build_train_dataset(cfg, return_dates=False, oversample_ratio=None, include_extreme=True):
    return HFNetDataset(
        data_dir=cfg.DATA.TRAIN_DIR,
        extreme_dir=cfg.DATA.EXTREME_DIR if include_extreme else None,
        oversample_ratio=cfg.TRAINER.OVERSAMPLE_RATIO if oversample_ratio is None else oversample_ratio,
        return_dates=return_dates,
    )


def build_validation_dataset(cfg, return_dates=False):
    return HFNetDataset(
        data_dir=cfg.DATA.VAL_DIR,
        extreme_dir=None,
        oversample_ratio=0.0,
        return_dates=return_dates,
    )


def build_test_dataset(cfg, return_dates=True):
    return HFNetDataset(
        data_dir=cfg.DATA.TEST_DIR,
        extreme_dir=None,
        oversample_ratio=0.0,
        return_dates=return_dates,
    )
