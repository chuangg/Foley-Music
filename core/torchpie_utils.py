# torchpie is available/missing, so: alternative implementations

import argparse
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
import torch
from pyhocon import ConfigFactory, ConfigTree


def _create_logger() -> logging.Logger:
    log = logging.getLogger("trainer")
    if not log.handlers:
        log.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        log.addHandler(handler)
        log.propagate = False
    return log


logger = _create_logger()


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self, name: str, fmt: str = ":.4f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)


def save_checkpoint(state: dict, is_best: bool, folder: str, filename: str = "checkpoint.pth.tar"):
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    filepath = out_dir / filename
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, out_dir / "model_best.pth.tar")


def load_args() -> ConfigTree:
    parser = argparse.ArgumentParser(description="Foley Music training")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="config/AtinPiano.conf",
        help="Path to HOCON config file",
    )
    parser.add_argument(
        "--experiment",
        "-e",
        type=str,
        default="default",
        help="Experiment filepath",
    )
    args, _ = parser.parse_known_args()
    return ConfigFactory.parse_file(args.config), args.experiment


config, run_fp = load_args()

experiment_path = str(Path("experiments") / run_fp)
os.makedirs(experiment_path, exist_ok=True)