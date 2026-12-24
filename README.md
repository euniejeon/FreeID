# FreeID: Calibrating Attention for Identity Preservation in Image-conditioned T2I Models (ICLR 2027)

> **FreeID: Calibrating Attention for Identity Preservation in Image-conditioned T2I Models**
>
> [Wongi Jeong](https://ignoww.github.io/)\*<sup>1</sup>,
> [Seunggyu Lee](https://www.linkedin.com/in/seunggyu-lee-18163b263/)\*<sup>1</sup>,
> [Suh Yoon Jeon](https://euniejeon.github.io/)\*<sup>1</sup>,
> [Kyungryeol Lee](https://krlee1.github.io/)\*<sup>1</sup>,
> [Se Young Chun](https://icl.snu.ac.kr/pi)†<sup>1,2</sup>
>
> <sup>1</sup>Dept. of Electrical and Computer Engineering, <sup>2</sup>INMC & IPAI, Seoul National University  
> \*equal contribution, †corresponding author
>
> [Project Page](https://ignoww.github.io/FreeID_project/) | [Paper](https://openreview.net/forum?id=9eaH7FWdY7)

## Introduction

<p align="center">
  <img src="assets/teaser.png" width="100%"/>
</p>

Image-conditioned T2I (IT2I) models take a reference image natively, yet the
identity still drifts under viewpoint changes and at small face scales. We find that these
models know *which* reference tokens to attend to, but not *how much*: **they under-weight
identity-critical facial features relative to hair and clothing.**

**FreeID** closes this gap at inference time by calibrating the model's own attention, without
any training or extra identity modules. It matches the facial keypoints of the reference to the
generated face and amplifies only those links, improving face similarity by up to 17.2% with
negligible quality degradation.

## Method

<p align="center">
  <img src="assets/method.png" width="90%"/>
</p>

- **Face token matching.** The facial keypoint tokens of the reference (eyes, nose, mouth) are
  matched to generation tokens through the model's own attention maps.
- **Adaptive attention bias.** A sparse bias amplifies only these identity-critical links. Its
  magnitude adapts per token and step through a closed-form bound on the attention-output
  drift, controlled by a single parameter τ.

## Installation

Requires Python 3.10, a CUDA GPU, and CMake with a C++ compiler (to build dlib).

```bash
pip install -r requirements.txt
```

## Usage

```bash
python freeid.py --model klein --ref_image datasets/unsplash/09.jpg \
    --prompt "A portrait photo of the same person, side profile view."
```

| `--model` | Backbone | Steps | τ |
| --- | --- | --- | --- |
| `klein` | [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 4 | 0.02 |
| `dev` | [FLUX.2-dev (4-bit)](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) | 28 | 0.001 |
| `longcat` | [LongCat-Image-Edit-Turbo](https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo) | 8 | 0.01 |

A larger `--tau` strengthens identity but can degrade the image, and `--tau 0` runs the base model.
See `python freeid.py --help` for all options.

## Evaluation

We use 25 identities each from [Unsplash](datasets/unsplash) and
[CelebA-HQ](https://github.com/tkarras/progressive_growing_of_gans), with 10 [prompts](datasets/prompts.txt).
CelebA-HQ cannot be redistributed, so we list the [image indices](datasets/celeba_hq_ids.txt).

```bash
# generate with and without FreeID
python freeid.py --ref_image datasets/unsplash/*.jpg --prompts_file datasets/prompts.txt --out_dir generated/freeid
python freeid.py --ref_image datasets/unsplash/*.jpg --prompts_file datasets/prompts.txt --out_dir generated/base --tau 0

# score (AdaFace needs its repository and IR-101 checkpoint)
pip install opencv-python insightface onnxruntime-gpu pyiqa
git clone https://github.com/mk-minchul/AdaFace.git
python evaluate.py --gen-dir generated --ref-dir datasets/unsplash --prompts-file datasets/prompts.txt \
    --adaface-repo AdaFace --adaface-checkpoint adaface_ir101_webface12m.ckpt
```

## Results

FreeID keeps the identity under viewpoint changes and at small face scales, where the base models drift.

<p align="center">
  <img src="assets/quali.jpg" width="100%"/>
</p>

Each cell shows the base model → + FreeID. InsightFace and AdaFace measure face similarity,
CLIP-IQA image quality and CLIP-T text alignment (higher is better).

| Dataset | Backbone | InsightFace | AdaFace | CLIP-IQA | CLIP-T |
| --- | --- | --- | --- | --- | --- |
| Unsplash | FLUX.2-klein | 0.478 → **0.537** | 0.446 → **0.504** | 0.655 → 0.656 | 0.236 → 0.236 |
| | FLUX.2-dev | 0.709 → **0.749** | 0.670 → **0.710** | 0.652 → 0.651 | 0.234 → 0.234 |
| | LongCat-Image-Edit-Turbo | 0.633 → **0.665** | 0.589 → **0.624** | 0.664 → 0.664 | 0.236 → 0.236 |
| CelebA-HQ | FLUX.2-klein | 0.417 → **0.485** | 0.401 → **0.470** | 0.670 → 0.670 | 0.231 → 0.230 |
| | FLUX.2-dev | 0.639 → **0.678** | 0.621 → **0.663** | 0.676 → 0.677 | 0.230 → 0.229 |
| | LongCat-Image-Edit-Turbo | 0.511 → **0.546** | 0.494 → **0.529** | 0.700 → 0.698 | 0.233 → 0.232 |

## Responsible use

FreeID is intended for research and consent-based personalization. Do not use it to create deceptive or harmful images of real people.

## License

The code is released under the [Apache License 2.0](LICENSE). The images in `datasets/unsplash`
are subject to the [Unsplash License](https://unsplash.com/license), and each backbone to its own license.

## Citation

The citation will be updated soon.
