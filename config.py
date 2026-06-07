import os

from yacs.config import CfgNode as CN


_C = CN()

_C.DATA = CN()
_C.DATA.STATION = "Bakar"
_C.DATA.TRAIN_DIR = "./Data/Train_dataset"
_C.DATA.VAL_DIR = "./Data/Val_dataset"
_C.DATA.TEST_DIR = "./Data/Test_dataset"
_C.DATA.EXTREME_DIR = "./Data/Ext_dataset"
_C.DATA.MEANSTD_DIR = "./Data/Bakar_for_model"
_C.DATA.TARGET_MEANSTD_KEY = "zhf_target"

_C.MODEL = CN()
_C.MODEL.NAME = "HFNet"
_C.MODEL.ATMO_INPUT_CHANNELS = [8, 4, 4, 4, 1, 4]
_C.MODEL.ATMO_SEQUENCE_LENGTH = 48
_C.MODEL.HFO_INPUT_SIZE = 1440
_C.MODEL.PSD_INPUT_SIZE = 61
_C.MODEL.OUTPUT_SIZE = 3
_C.MODEL.DROPOUT = 0.1
_C.MODEL.SPATIAL_HIDDEN_CHANNELS = 64
_C.MODEL.SPATIAL_MID_CHANNELS = 256
_C.MODEL.SPATIAL_OUTPUT_CHANNELS = 512
_C.MODEL.TEMPORAL_OUTPUT_CHANNELS = 256
_C.MODEL.TEMPORAL_KERNEL_SIZE = 5
_C.MODEL.ATMO_RESIDUAL_BLOCKS = 2
_C.MODEL.FUSION_DIM1 = 512
_C.MODEL.FUSION_DIM2 = 8192
_C.MODEL.FUSION_RESIDUAL_BLOCKS = 4

_C.OPTIMIZER = CN()
_C.OPTIMIZER.TYPE = "adamw"
_C.OPTIMIZER.LR = 1e-5
_C.OPTIMIZER.WEIGHT_DECAY = 1e-2

_C.LOSS = CN()
_C.LOSS.TYPE = "mse"

_C.TRAINER = CN()
_C.TRAINER.EPOCHS = 200
_C.TRAINER.BATCH_SIZE = 30
_C.TRAINER.NUM_WORKERS = 4
_C.TRAINER.TRAIN_NUM_WORKERS_CAP = 4
_C.TRAINER.PREFETCH_FACTOR = 1
_C.TRAINER.PIN_MEMORY = True
_C.TRAINER.DROP_LAST_TRAIN = True
_C.TRAINER.LOG_INTERVAL = 10
_C.TRAINER.EMPTY_CUDA_CACHE = True
_C.TRAINER.EMPTY_CUDA_CACHE_EVERY = 10
_C.TRAINER.OVERSAMPLE_RATIO = 0.1
_C.TRAINER.WHICH_PART = "1gpu"
_C.TRAINER.VERSION = 1
_C.TRAINER.CHECKPOINT_INTERVAL_EPOCHS = 25

_C.VALIDATION = CN()
_C.VALIDATION.BATCH_SIZE = 16
_C.VALIDATION.NUM_WORKERS_CAP = 2

_C.TEST = CN()
_C.TEST.BATCH_SIZE = 8
_C.TEST.NUM_WORKERS_CAP = 2
_C.TEST.SAVE_PLOTS = True

_C.WANDB = CN()
_C.WANDB.ENABLED = False
_C.WANDB.PROJECT = "hfnet"
_C.WANDB.ENTITY = ""
_C.WANDB.RUN_NAME = ""
_C.WANDB.API_KEY = ""

_C.OUTPUT_ROOT = "./outputs"
_C.OUTPUT_NAME_TEMPLATE = "{station}_{model}_ERA5_e{epochs}_b{batch_size}_lr{lr}_os{oversample_ratio}_{which_part}_v{version}"


def format_learning_rate(value):
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def build_run_folder_name(cfg):
    return cfg.OUTPUT_NAME_TEMPLATE.format(
        station=cfg.DATA.STATION,
        model=cfg.MODEL.NAME,
        epochs=cfg.TRAINER.EPOCHS,
        batch_size=cfg.TRAINER.BATCH_SIZE,
        lr=format_learning_rate(cfg.OPTIMIZER.LR),
        oversample_ratio=cfg.TRAINER.OVERSAMPLE_RATIO,
        which_part=cfg.TRAINER.WHICH_PART,
        version=cfg.TRAINER.VERSION,
    )


def build_output_dir(cfg):
    return os.path.join(cfg.OUTPUT_ROOT, build_run_folder_name(cfg))


def get_cfg_defaults():
    return _C.clone()
