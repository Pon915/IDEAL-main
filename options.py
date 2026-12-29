"""Edit the paths and dataset names below before running train.py or test.py."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Set DATA_ROOT to the directory containing the dataset folders.
DATA_ROOT = ROOT.parent / "DataSet"
TRAIN_DATASET = "MSRS"
TEST_DATASET = "MSRS"
WEIGHTS = ROOT / "checkpoints" / "fusion.pth"
TEST_RESULTS = ROOT / "results"
TRAIN_RESULTS = ROOT / "runs"
LOG_DIR = ROOT / "logs"


def data_options(parser, dataset):
    parser.add_argument("--dataroot", type=Path, default=DATA_ROOT,
                        help="Parent directory of the dataset folders.")
    parser.add_argument("--dataname", default=dataset)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index, or -1 for CPU.")
    parser.add_argument("--nThreads", type=int, default=0, help="Data loading workers.")


class TrainOptions:
    def __init__(self):
        self.parser = p = argparse.ArgumentParser(description="Train IDEAL on registered image pairs.")
        data_options(p, TRAIN_DATASET)
        p.set_defaults(nThreads=4)
        p.add_argument("--phase", default="train")
        p.add_argument("--batch_size", type=int, default=16)
        p.add_argument("--lr", type=float, default=0.002)
        p.add_argument("--weight_decay", type=float, default=1e-4)
        p.add_argument("--n_ep", type=int, default=200)
        p.add_argument("--seed", type=int, default=2389)
        p.add_argument("--w_int", type=float, default=10.0)
        p.add_argument("--w_grad", type=float, default=10.0)
        p.add_argument("--grad_clip", type=float, default=1.0)
        p.add_argument("--detach-attention", action="store_true",
                       help="Stop the fusion gradient at the attention map, as in the supplied checkpoint.")
        p.add_argument("--resume", type=Path, help="Training checkpoint with optimizer state.")
        p.add_argument("--name", default="IDEAL")
        p.add_argument("--display_dir", type=Path, default=LOG_DIR)
        p.add_argument("--result_dir", type=Path, default=TRAIN_RESULTS)
        p.add_argument("--img_save_freq", type=int, default=10, help="Set to zero to skip previews.")
        p.add_argument("--model_save_freq", type=int, default=10)

    def parse(self, args=None):
        opt = self.parser.parse_args(args)
        if min(opt.batch_size, opt.n_ep, opt.model_save_freq) < 1 or opt.img_save_freq < 0:
            self.parser.error("Invalid batch size, epoch count or save interval.")
        return opt


class TestOptions:
    def __init__(self):
        self.parser = p = argparse.ArgumentParser(description="Fuse registered visible and infrared images.")
        data_options(p, TEST_DATASET)
        p.add_argument("--phase", default="test", help="Test folder shared by all datasets.")
        p.add_argument("--resume", type=Path, default=WEIGHTS, help="Path to the fusion weights.")
        p.add_argument("--name", default="", help="Optional output subdirectory.")
        p.add_argument("--result_dir", type=Path, help="Defaults to results/<dataset>.")
        p.add_argument("--batch_size", type=int, default=1, help="Use one for mixed resolutions.")
        p.add_argument("--chunk", type=int, default=4096, help="Query chunk size. Zero disables chunking.")
        group = p.add_mutually_exclusive_group()
        group.add_argument("--image", help="One filename shared by the input folders.")
        group.add_argument("--split", type=Path, help="Text file with one filename per line.")
        group.add_argument("--all", action="store_true", help="Process all matching pairs (default).")

    def parse(self, args=None):
        opt = self.parser.parse_args(args)
        if opt.chunk < 0 or opt.batch_size < 1:
            self.parser.error("Use a nonnegative chunk size and a positive batch size.")
        if opt.result_dir is None:
            opt.result_dir = Path(TEST_RESULTS) / opt.dataname
        return opt
