<h1 align="center"><a href="https://proceedings.mlr.press/v306/pan26d.html">IDEAL · Difference-Aware Decision Learning for Multimodal Image Fusion</a></h1>

<p align="center">
  Hao Pan<sup>1</sup> &emsp; Jian Dai<sup>2</sup> &emsp; Yuan Sun<sup>3</sup> &emsp; Zhenwen Ren<sup>1,*</sup> &emsp; Xingfeng Li<sup>1,*</sup>
</p>
<p align="center">
  <sup>1</sup>Southwest University of Science and Technology &emsp;
  <sup>2</sup>Southwest Automation Research Institute &emsp;
  <sup>3</sup>Sichuan University<br>
  <sup>*</sup>Corresponding authors
</p>
<p align="center"><strong>43rd International Conference on Machine Learning &nbsp;·&nbsp; ICML 2026</strong></p>

## Method overview

How much should infrared and visible features contribute at each location? IDEAL answers this question at four scales. **Modal Difference Attention (MDA)** locates cross-modal differences. **Conditional Decision Gating (CDG)** combines them with spectral energy, complementary detail and entropy. When the evidence is weak, the gate moves toward equal weighting. A decoder reconstructs luminance and combines it with the visible image's chroma.

![IDEAL encoders, modal difference attention, conditional decision gating and decoder](assets/framework.png)

## Installation

Run the commands below from the project root. The inference environment was tested with Python 3.12, PyTorch 2.9.0, torchvision 0.24.0 and CUDA 12.6. CPU inference is supported.

```bash
conda create -n ideal python=3.12 -y
conda activate ideal
python -m pip install -r requirements.txt
```

For a specific CUDA build, install a matching PyTorch and torchvision pair using the [PyTorch installer](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

## Data setup

Edit [options.py](options.py) to set `DATA_ROOT` to the folder containing your datasets. Set `TRAIN_DATASET` and `TEST_DATASET` to the corresponding folder names. 

```text
DataSet/
└── MSRS/
    ├── train/
    │   ├── ir/
    │   └── vi/
    └── test/
        ├── ir/
        └── vi/
```

Use the same `test/ir/` and `test/vi/` layout for every dataset. Paired images must share a filename and dimensions. Testing skips unpaired files with a warning.

## Testing

Set `WEIGHTS` and `TEST_RESULTS` in [options.py](options.py), then run [test.py](test.py). The default weights are [checkpoints/fusion.pth](checkpoints/fusion.pth). Fused images are saved under `results/<dataset>/`.

## Training

Set `TRAIN_RESULTS` and `LOG_DIR` in [options.py](options.py), then run [train.py](train.py). Training reads paired images from `<dataset>/train/`.

## Visual comparisons from the paper

![Infrared and visible fusion comparisons from the paper](assets/comparison.png)

## Citation

```bibtex
@inproceedings{pan26d,
  title     = {Difference-Aware Decision Learning for Multimodal Image Fusion},
  author    = {Pan, Hao and Dai, Jian and Sun, Yuan and Ren, Zhenwen and Li, Xingfeng},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {95745--95762},
  publisher = {PMLR},
  year      = {2026},
}
```

## Acknowledgments

We thank the authors of MSRS, M3FD, FMB and IVIF-ZOO for providing the datasets and evaluation tools. Some codes are brought from [PSFusion](https://github.com/Linfeng-Tang/PSFusion), [SDCFusion](https://github.com/XiaoW-Liu/SDCFusion). Thanks for their excellent works.
