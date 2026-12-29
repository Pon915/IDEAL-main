"""Aligned infrared and visible images for IDEAL."""

import warnings
from pathlib import Path

import numpy as np
import torch
from natsort import natsorted
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def _folders(opts):
    root = Path(opts.dataroot) / opts.dataname / opts.phase
    for ir, vi in (("ir", "vi"), ("Ir", "Vis"), ("Infrared", "Visible")):
        if (root / ir).is_dir() and (root / vi).is_dir():
            return root / ir, root / vi
    raise FileNotFoundError(f"Expected ir/vi, Ir/Vis or Infrared/Visible under {root}")


def _names(ir, vi, image=None, split=None, *, skip_unpaired=False):
    if image:
        names = [image]
    elif split:
        lines = Path(split).read_text(encoding="utf-8-sig").splitlines()
        names = [s.strip() for s in lines if s.strip()]
    else:
        def files(folder):
            extensions = {".png", ".jpg", ".jpeg", ".bmp"}
            return {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions}

        infrared, visible = files(ir), files(vi)
        unmatched = infrared ^ visible
        if unmatched:
            if not skip_unpaired:
                raise ValueError(f"Input names differ. Check {sorted(unmatched)[:5]}")
            warnings.warn(
                f"Skipping {len(unmatched)} unpaired test files. "
                f"Missing infrared: {sorted(visible - infrared)[:5]}. "
                f"Missing visible: {sorted(infrared - visible)[:5]}.",
                stacklevel=2,
            )
        names = natsorted(infrared & visible)
    if not names or len(set(names)) != len(names):
        raise ValueError("The image list must be nonempty and contain unique names.")
    for name in names:
        if Path(name).name != name:
            raise ValueError(f"Expected a filename without directories, got {name}")
        for folder in (ir, vi):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
    return names


def _read(ir, vi, name):
    with Image.open(ir / name) as t, Image.open(vi / name) as v:
        if t.size != v.size:
            raise ValueError(f"Unaligned pair {name} with dimensions {t.size} and {v.size}")
        return t.convert("L"), v.convert("RGB")


class MSRSData(Dataset):
    """Sample synchronized flips, quarter turns and 256-pixel crops."""

    def __init__(self, opts, is_train=True):
        self.ir, self.vi = _folders(opts)
        self.names = _names(self.ir, self.vi)
        self.is_train = is_train
        self.seed = opts.seed if is_train else None
        self.sizes = []
        for name in self.names:
            with Image.open(self.ir / name) as img:
                w, h = img.size
            if self.is_train and min(w, h) < 256:
                raise ValueError(f"{name} is too small for a 256 x 256 crop.")
            self.sizes.append((w, h))
        if self.is_train:
            self.set_epoch(0)

    def set_epoch(self, epoch):
        # Generate the entire plan before workers start so worker count cannot change it.
        rng = np.random.RandomState(np.random.SeedSequence([self.seed, epoch]).generate_state(4))
        self.plan = []
        for i in rng.permutation(len(self.names)):
            flip = rng.randint(3)
            turns = 1 + rng.randint(4)
            w, h = self.sizes[i]
            if turns % 2:
                w, h = h, w
            y = rng.randint(h - 255)
            x = rng.randint(w - 255)
            self.plan.append((i, flip, turns, y, x))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        if not self.is_train:
            name = self.names[index]
            ir, vi = _read(self.ir, self.vi, name)
            return to_tensor(ir), to_tensor(vi), name
        i, flip, turns, y, x = self.plan[index]
        ir, vi = _read(self.ir, self.vi, self.names[i])
        pair = np.dstack((np.asarray(vi), np.asarray(ir)))
        if flip < 2:
            pair = np.flip(pair, axis=flip)
        pair = np.rot90(pair, turns)
        patch = torch.from_numpy(pair[y:y + 256, x:x + 256].copy()).permute(2, 0, 1)
        return patch[3:], patch[:3]


class FusionData(Dataset):
    """Retain original dimensions for output after inference on a 32-pixel grid."""

    def __init__(self, opts, align=32):
        self.ir, self.vi = _folders(opts)
        self.names = _names(self.ir, self.vi, opts.image, opts.split, skip_unpaired=True)
        self.align = align

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        ir, vi = _read(self.ir, self.vi, name)
        width, height = vi.size
        size = tuple(n - n % self.align for n in vi.size)
        if min(size) < 128:
            raise ValueError(f"{name} is too small for four scales with 8 x 8 patches.")
        ir = ir.resize(size, Image.Resampling.BICUBIC)
        vi = vi.resize(size, Image.Resampling.BICUBIC)
        return to_tensor(ir), to_tensor(vi), name, width, height
