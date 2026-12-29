"""Runtime helpers shared by training and inference."""

import logging
from pathlib import Path

import torch


def select_device(gpu):
    if gpu < 0 or not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return torch.device("cpu")
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    return torch.device("cuda", gpu)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def logger_config(log_path, logging_name="IDEAL"):
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logging_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s"))
        logger.addHandler(handler)
    return logger
