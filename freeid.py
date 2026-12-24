"""FreeID: Calibrating Attention for Identity Preservation in Image-conditioned T2I Models.

FreeID is a training-free plug-in for image-conditioned T2I (IT2I) transformers.
At every denoising step it
  (a) matches facial keypoint tokens of the reference image to generation tokens, using the
      model's own attention (Sec. 4.1), and
  (b) adds a sparse bias to the matched generation-to-reference attention logits (Sec. 4.2),
      whose magnitude is set by a closed-form bound on the attention-output drift (Sec. 4.3).

Example:
    python freeid.py --model klein --ref_image person.jpg \
        --prompt "A portrait photo of the same person, side profile view."
"""

import argparse
from pathlib import Path

import diffusers
import face_recognition
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from PIL import Image
from scipy.ndimage import binary_closing, gaussian_filter

# tau follows Table A1; a good starting point for a new model is 1.5 / (num_blocks * num_steps).
# match_block:   single-stream block whose attention is used for face token matching.
# match_biased:  whether matching reads that block's attention after (True) or before (False) the bias.
# ref_size:      if set, pad the reference to a square and resize it to this resolution.
MODELS = {
    "klein": dict(
        pipeline="Flux2KleinPipeline", repo="black-forest-labs/FLUX.2-klein-4B",
        tau=0.02, steps=4, match_block=10, match_biased=True, ref_size=512,
        pipe_kwargs=dict(height=1024, width=1024),
    ),
    "dev": dict(
        pipeline="Flux2Pipeline", repo="diffusers/FLUX.2-dev-bnb-4bit",
        tau=0.001, steps=28, match_block=24, match_biased=True, ref_size=512,
        pipe_kwargs=dict(height=1024, width=1024),
    ),
    "longcat": dict(
        pipeline="LongCatImageEditPipeline", repo="meituan-longcat/LongCat-Image-Edit-Turbo",
        tau=0.01, steps=8, match_block=10, match_biased=False, ref_size=None,
        pipe_kwargs=dict(negative_prompt=""),
    ),
}

# The K = 4 facial keypoints, as groups of `face_recognition` landmarks.
KEYPOINTS = {
    "left_eye": ("left_eye",),
    "right_eye": ("right_eye",),
    "nose": ("nose_bridge", "nose_tip"),
    "mouth": ("top_lip", "bottom_lip"),
}

EPS = 1e-6


# ── Face token matching (Sec. 4.1) ────────────────────────────────────────────


def keypoint_tokens(landmarks, image_size, grid_h, grid_w):
    """Map each keypoint group to the reference tokens R_k that contain its landmarks."""
    width, height = image_size
    groups = []
    for names in KEYPOINTS.values():
        tokens = {
            min(int(y / height * grid_h), grid_h - 1) * grid_w + min(int(x / width * grid_w), grid_w - 1)
            for name in names
            for x, y in landmarks.get(name, [])
        }
        if tokens:
            groups.append(sorted(tokens))
    return groups


def otsu_threshold(values):
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    weight_lo = np.cumsum(hist).astype(np.float64)
    weight_hi = hist.sum() - weight_lo
    sum_lo = np.cumsum(hist * centers)
    mean_lo = sum_lo / np.maximum(weight_lo, 1e-8)
    mean_hi = (sum_lo[-1] - sum_lo) / np.maximum(weight_hi, 1e-8)
    return centers[np.argmax(weight_lo * weight_hi * (mean_lo - mean_hi) ** 2)]


def match_generation_tokens(attn, groups, grid_h, grid_w, sigma=2.0):
    """Generation tokens aligned with any keypoint group (Eq. 2 followed by Otsu's method).

    attn: generation-to-reference attention A^I, [N_Z, N_I].
    """
    matched = np.zeros((grid_h, grid_w), dtype=bool)
    for tokens in groups:
        response = attn[:, tokens].sum(dim=-1).reshape(grid_h, grid_w).cpu().numpy()
        response = gaussian_filter(response, sigma=sigma)
        matched |= binary_closing(response >= otsu_threshold(response), iterations=2)
    return torch.from_numpy(matched.flatten()).nonzero().squeeze(-1).to(attn.device)


# ── Attention bias injection (Sec. 4.2, 4.3) ──────────────────────────────────


def select_reference_tokens(attn, r):
    """Per row, keep the top-ranked reference tokens whose cumulative mass reaches r."""
    values, order = attn.sort(dim=-1, descending=True)
    mass_before = values.cumsum(dim=-1) - values
    keep = mass_before < r * values.sum(dim=-1, keepdim=True)
    return torch.zeros_like(keep).scatter(-1, order, keep)


def adaptive_bias(attn, values, mask, tau):
    """Largest per-token bias whose attention-output drift stays within tau (Eq. 5, A11, A12).

    attn: attention of the matched tokens, [n, N]. values: [N, d]. mask: selected keys, [n, N].
    """
    selected = attn * mask
    p = selected.sum(dim=-1, keepdim=True).clamp(EPS, 1 - EPS)
    v_in = selected @ values / p
    v_out = (attn - selected) @ values / (1 - p)
    drift = (v_in - v_out).norm(dim=-1, keepdim=True)
    delta = torch.minimum(tau / (drift + EPS), 1 - p - EPS).clamp_min(0)
    return torch.log((p + delta) * (1 - p) / (p * (1 - p - delta)))  # [n, 1]


class FreeID:
    """Installs FreeID on the single-stream blocks of an IT2I transformer.

    Call `set_reference(image)` once per reference image and `restart()` before each generation.
    tau=0 recovers the base model.
    """

    def __init__(self, transformer, tau, r=0.8, match_block=10, match_biased=True):
        self.tau, self.r = tau, r
        self.match_block, self.match_biased = match_block, match_biased
        self.set_reference(None)
        for idx, block in enumerate(transformer.single_transformer_blocks):
            is_flux2 = hasattr(block.attn, "to_qkv_mlp_proj")
            processor = Flux2FreeIDAttnProcessor if is_flux2 else LongCatFreeIDAttnProcessor
            block.attn.set_processor(processor(self, idx))
        transformer.register_forward_pre_hook(self._before_step, with_kwargs=True)
        transformer.register_forward_hook(self._after_step)

    def set_reference(self, image):
        """Detect facial keypoints in the reference image and reset the matching state."""
        self.landmarks = None
        self.image_size = image.size if image is not None else None
        if image is not None:
            faces = face_recognition.face_landmarks(np.array(image))
            if faces:
                self.landmarks = faces[0]
            else:
                print("[FreeID] No face detected; matching against the whole reference image.")
        self.restart()

    def restart(self):
        """Forget the matched tokens, so that the next step runs without bias."""
        self.attn = None         # A^I at the matching block, [N_Z, N_I]
        self.gen_tokens = None   # matched generation tokens, [n]
        self.bias_mask = None    # rows of M_bias for the matched tokens, [n, N_I]

    def _before_step(self, _module, _args, kwargs):
        # Image tokens are ordered as [generation, reference]; ids are (frame, row, column, ...).
        ids = kwargs["img_ids"]
        ids = ids[0] if ids.ndim == 3 else ids
        is_gen = ids[:, 0] == ids[0, 0]
        self.num_txt = kwargs["encoder_hidden_states"].shape[1]
        self.num_gen = int(is_gen.sum())
        self.gen_grid = self._grid(ids[is_gen])
        self.ref_grid = self._grid(ids[~is_gen])

    @staticmethod
    def _grid(ids):
        return tuple(int(ids[:, i].max() - ids[:, i].min()) + 1 for i in (1, 2))

    def _after_step(self, _module, _args, _output):
        """Update the matched tokens, which are used in the next denoising step."""
        if self.attn is None:
            return
        if self.landmarks is not None:
            groups = keypoint_tokens(self.landmarks, self.image_size, *self.ref_grid)
        else:
            groups = [list(range(self.attn.shape[1]))]
        self.gen_tokens = match_generation_tokens(self.attn, groups, *self.gen_grid)
        self.bias_mask = select_reference_tokens(self.attn[self.gen_tokens], self.r)
        self.attn = None

    def attention(self, q, k, v, block_idx):
        """Joint attention over [text, generation, reference] tokens; q, k, v: [1, heads, N, d]."""
        out = F.scaled_dot_product_attention(q, k, v)
        if self.tau <= 0:
            return out
        q, k, v = q[0].float(), k[0].float(), v[0].float()
        ref_start = self.num_txt + self.num_gen
        scale = q.shape[-1] ** -0.5

        attn_inj = None
        if self.gen_tokens is not None and len(self.gen_tokens) > 0:
            rows = self.num_txt + self.gen_tokens
            scores = q[:, rows] @ k.mT * scale
            mask = F.pad(self.bias_mask, (ref_start, 0))
            beta = adaptive_bias(scores.softmax(dim=-1).mean(dim=0), v.mean(dim=0), mask, self.tau)
            attn_inj = (scores + beta * mask).softmax(dim=-1)  # Eq. 3
            out[0, :, rows] = (attn_inj @ v).to(out.dtype)

        if block_idx == self.match_block:
            self.attn = torch.cat([
                (chunk @ k.mT * scale).softmax(dim=-1)[..., ref_start:].mean(dim=0)
                for chunk in q[:, self.num_txt:ref_start].split(512, dim=1)
            ])
            if self.match_biased and attn_inj is not None:
                self.attn[self.gen_tokens] = attn_inj[..., ref_start:].mean(dim=0)
        return out


class FreeIDAttnProcessor:
    def __init__(self, freeid, block_idx):
        self.freeid, self.block_idx = freeid, block_idx

    def attend(self, attn, q, k, v, image_rotary_emb):
        q, k, v = (x.unflatten(-1, (attn.heads, -1)) for x in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        out = self.freeid.attention(*(x.transpose(1, 2) for x in (q, k, v)), self.block_idx)
        return out.transpose(1, 2).flatten(2)


# diffusers passes these arguments by position, so each signature follows the stock processor.
class Flux2FreeIDAttnProcessor(FreeIDAttnProcessor):
    """FLUX.2 single-stream block, where attention and MLP share their projections."""

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        qkv, mlp = attn.to_qkv_mlp_proj(hidden_states).split(
            [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        out = self.attend(attn, *qkv.chunk(3, dim=-1), image_rotary_emb)
        return attn.to_out(torch.cat([out, attn.mlp_act_fn(mlp)], dim=-1))


class LongCatFreeIDAttnProcessor(FreeIDAttnProcessor):
    """LongCat-Image single-stream block."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 image_rotary_emb=None):
        q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        return self.attend(attn, q, k, v, image_rotary_emb)


# ── Inference ─────────────────────────────────────────────────────────────────


def load_reference(path, size=None):
    image = Image.open(path).convert("RGB")
    if size is None:
        return image
    side = max(image.size)
    square = Image.new("RGB", (side, side))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square.resize((size, size), Image.BILINEAR)


def parse_args():
    parser = argparse.ArgumentParser(description="FreeID inference")
    parser.add_argument("--model", choices=MODELS, default="klein")
    parser.add_argument("--model_path", help="local checkpoint or Hub id overriding the default")
    parser.add_argument("--ref_image", nargs="+", required=True, help="one or more reference images")
    parser.add_argument("--prompt", nargs="+", help="one or more prompts")
    parser.add_argument("--prompts_file", help="text file with one prompt per line")
    parser.add_argument("--tau", type=float, help="drift bound; 0 disables FreeID (default: per model)")
    parser.add_argument("--r", type=float, default=0.8, help="cumulative attention mass (default: 0.8)")
    parser.add_argument("--steps", type=int, help="denoising steps (default: per model)")
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="the i-th prompt uses seed + i")
    parser.add_argument("--out_dir", default="output")
    parser.add_argument("--offload", action="store_true", help="offload idle sub-models to the CPU")
    args = parser.parse_args()
    if bool(args.prompt) == bool(args.prompts_file):
        parser.error("specify exactly one of --prompt and --prompts_file")
    return args


def main():
    args = parse_args()
    cfg = MODELS[args.model]
    prompts = args.prompt or [
        line.strip() for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    pipe = getattr(diffusers, cfg["pipeline"]).from_pretrained(
        args.model_path or cfg["repo"], torch_dtype=torch.bfloat16)
    if args.offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    freeid = FreeID(
        pipe.transformer, tau=cfg["tau"] if args.tau is None else args.tau, r=args.r,
        match_block=cfg["match_block"], match_biased=cfg["match_biased"])

    for path in args.ref_image:
        reference = load_reference(path, cfg["ref_size"])
        freeid.set_reference(reference)
        out_dir = Path(args.out_dir) / Path(path).stem
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, prompt in enumerate(prompts):
            freeid.restart()
            image = pipe(
                image=reference, prompt=prompt,
                num_inference_steps=args.steps or cfg["steps"], guidance_scale=args.guidance_scale,
                generator=torch.Generator("cuda").manual_seed(args.seed + i), **cfg["pipe_kwargs"],
            ).images[0]
            name = "".join(c if c.isalnum() else "_" for c in prompt)[:50].strip("_")
            image.save(out_dir / f"{i + 1:02d}_{name}.png")
            print(f"[{i + 1}/{len(prompts)}] {out_dir / f'{i + 1:02d}_{name}.png'}")


if __name__ == "__main__":
    main()
