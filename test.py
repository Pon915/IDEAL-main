"""Run IDEAL on aligned infrared and visible images."""

import torch
from torch.utils.data import DataLoader

from create_dataset import FusionData
from network import FusionNet
from options import TestOptions
from saver import resume, save_img_single
from utils import select_device


@torch.inference_mode()
def main(args=None):
    opts = TestOptions().parse(args)
    device = select_device(opts.gpu)
    model = FusionNet(query_chunk=opts.chunk).to(device)
    resume(model, model_save_path=opts.resume, is_train=False)
    model.eval()

    dataset = FusionData(opts)
    loader = DataLoader(dataset, batch_size=opts.batch_size, shuffle=False,
                        num_workers=opts.nThreads, pin_memory=device.type == "cuda")
    output = opts.result_dir / opts.name
    output.mkdir(parents=True, exist_ok=True)
    print(f"Fusing {len(dataset)} pairs on {device} with {opts.resume}", flush=True)
    for ir, vi, names, widths, heights in loader:
        _, fused = model(vi.to(device), ir.to(device))
        for rgb, name, width, height in zip(fused, names, widths, heights):
            save_img_single(rgb, output / name, int(width), int(height))
    print(f"Saved {len(dataset)} images to {output}")


if __name__ == "__main__":
    main()
