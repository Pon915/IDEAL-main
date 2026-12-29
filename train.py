"""Train IDEAL on paired visible and infrared images."""

from time import perf_counter

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from create_dataset import MSRSData
from losses import FusionLoss, Sobelxy
from network import FusionNet, RGB2YCrCb
from options import TrainOptions
from saver import Saver, resume
from utils import count_parameters, logger_config, select_device


def main(args=None):
    opts = TrainOptions().parse(args)
    device = select_device(opts.gpu)
    torch.manual_seed(opts.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = FusionNet(gate_detach_A=opts.detach_attention).to(device)
    optimizer = AdamW(model.parameters(), lr=opts.lr, weight_decay=opts.weight_decay)
    dataset = MSRSData(opts)
    loader = DataLoader(dataset, batch_size=opts.batch_size, shuffle=False,
                        num_workers=opts.nThreads, pin_memory=device.type == "cuda", drop_last=True)
    if not len(loader):
        raise ValueError("The training set must contain at least one full batch.")

    start, step = 0, 0
    if opts.resume:
        _, _, start, step = resume(model, optimizer, opts.resume, options=opts)
        if start >= opts.n_ep:
            raise ValueError("The checkpoint already reached the requested epoch count.")

    logger = logger_config(opts.display_dir / opts.name / "train.log")
    logger.info("Device %s | %d parameters | %d pairs | seed %d | detach attention %s",
                device, count_parameters(model), len(dataset), opts.seed, opts.detach_attention)
    saver = Saver(opts)
    sobel = Sobelxy(device)
    for epoch in range(start, opts.n_ep):
        model.train()
        dataset.set_epoch(epoch)
        totals = torch.zeros(3, device=device)
        started = perf_counter()
        for ir, vi in loader:
            vi = vi.to(device).float().div_(255).contiguous()
            ir = ir.to(device).float().div_(255).contiguous()
            optimizer.zero_grad(set_to_none=True)
            fused_y, fused_rgb = model(vi, ir)
            total, intensity, gradient = FusionLoss(
                RGB2YCrCb(vi)[0], ir, fused_y, weights=(opts.w_int, opts.w_grad), sobel=sobel
            )
            total.backward()
            if opts.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), opts.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack([total, intensity, gradient]).detach()
            step += 1

        means = totals / len(loader)
        if not torch.isfinite(means).all():
            raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
        logger.info("Epoch %d/%d | loss %.6f | intensity %.6f | gradient %.6f | %.2fs",
                    epoch + 1, opts.n_ep, *means.tolist(), perf_counter() - started)
        if opts.img_save_freq and (epoch + 1) % opts.img_save_freq == 0:
            saver.write_img(epoch, vi, ir, fused_y, fused_rgb)
        if (epoch + 1) % opts.model_save_freq == 0 or epoch + 1 == opts.n_ep:
            saver.write_model(model, optimizer, epoch, step)


if __name__ == "__main__":
    main()
