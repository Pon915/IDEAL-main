"""Image export and checkpoint I/O."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image


def save_img_single(img, name, width=None, height=None):
    """Normalize across all RGB channels, quantize, then restore the source size."""
    data = img.detach().cpu().float().numpy()
    low, high = data.min(), data.max()
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"Invalid or constant output for {name}")
    pixels = (((data - low) / (high - low)).transpose(1, 2, 0) * 255.0).astype(np.uint8)
    output = Image.fromarray(pixels)
    if width is not None and height is not None and output.size != (width, height):
        output = output.resize((width, height), Image.Resampling.BICUBIC)
    output.save(name)


def resume(model, optimizer=None, model_save_path=None, is_train=True, *, options=None):
    """Load model weights strictly and resume a saved run at the next epoch."""
    checkpoint = torch.load(model_save_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint.get("MTAN", checkpoint))
    model.load_state_dict(state, strict=True)
    start, step = 0, 0
    if is_train:
        if optimizer is None or checkpoint.get("optimizer") is None:
            raise ValueError("Resuming training requires a training checkpoint with optimizer state.")
        if options is not None:
            config = checkpoint.get("config", {})
            seed = checkpoint.get("seed", config.get("seed"))
            detach = checkpoint.get("detach_attention")
            if detach is None and "train_attention" in config:
                detach = not config["train_attention"]
            if seed is not None and seed != options.seed:
                raise ValueError("Use the seed saved with the training checkpoint.")
            if detach is not None and detach != options.detach_attention:
                raise ValueError("Match the attention gradient setting of the training checkpoint.")
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint.get("epoch", checkpoint.get("ep", -1)) + 1
        step = checkpoint.get("step", checkpoint.get("total_it", 0))
    return model, optimizer, start, step


class Saver:
    def __init__(self, opts):
        self.model_dir = Path(opts.result_dir) / opts.name
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir = self.model_dir / "images"
        self.seed = opts.seed
        self.detach_attention = opts.detach_attention

    def write_img(self, epoch, img_vi, img_ir, fused_y, fused_rgb):
        self.image_dir.mkdir(exist_ok=True)
        top = torch.cat([img_vi[:1], img_ir[:1].expand(-1, 3, -1, -1)], dim=3)
        bottom = torch.cat([fused_rgb[:1].detach(), fused_y[:1].detach().expand(-1, 3, -1, -1)], dim=3)
        save_image(torch.cat([top, bottom], dim=2), self.image_dir / f"{epoch + 1:05d}.jpg")

    def write_model(self, model, optimizer, epoch, step):
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "seed": self.seed,
            "detach_attention": self.detach_attention,
        }
        path = self.model_dir / "fusion.pth"
        temp = path.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(path)
        if (epoch + 1) % 100 == 0:
            torch.save(state, self.model_dir / f"fusion_{epoch + 1}.pth")
        return path
