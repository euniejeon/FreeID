"""Evaluate generated images with InsightFace, AdaFace, CLIP-IQA and CLIP-T.

Expected layout (`freeid.py --out_dir generated/<method>` produces it):
    generated/<method>/<reference name>/<prompt number>_*.png
    references/<reference name>.jpg
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def to_float(value):
    return float(value.item()) if torch.is_tensor(value) else float(value)


def to_adaface_input(aligned_bgr):
    """Convert an aligned 112x112 BGR uint8 face to a [1, 3, 112, 112] tensor in [-1, 1]."""
    image = (aligned_bgr.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)


class CLIPIqaMetric:
    name = "clip_iqa"

    def __init__(self, device: str):
        import pyiqa

        self.metric = pyiqa.create_metric("clipiqa", device=device)

    def score(self, prompt_text: str, gen_path: str) -> float | None:
        del prompt_text

        try:
            value = self.metric(gen_path)
            return to_float(value)
        except Exception:
            return None


class CLIPTextMetric:
    name = "clip_t"

    def __init__(self, model_name: str, device: str):
        from transformers import AutoProcessor, CLIPModel

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()
        self.model.to(self.device)
        self.text_cache: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def _get_text_embedding(self, prompt_text: str) -> torch.Tensor:
        if prompt_text in self.text_cache:
            return self.text_cache[prompt_text]

        inputs = self.processor(
            text=[prompt_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        text_emb = self.model.get_text_features(**inputs)
        text_emb = F.normalize(text_emb, dim=-1)
        self.text_cache[prompt_text] = text_emb
        return text_emb

    @torch.inference_mode()
    def score(self, prompt_text: str, gen_path: str) -> float | None:
        if not prompt_text:
            return None

        with Image.open(gen_path) as img:
            image = img.convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")

        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        image_emb = self.model.get_image_features(**inputs)
        image_emb = F.normalize(image_emb, dim=-1)
        text_emb = self._get_text_embedding(prompt_text)
        value = torch.sum(image_emb * text_emb, dim=-1)
        return to_float(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gen-dir', type=Path, required=True)
    p.add_argument('--ref-dir', type=Path)
    p.add_argument('--prompts-file', type=Path)
    p.add_argument('--out-dir', type=Path, default=Path('metric_results'))
    p.add_argument('--metrics', default='insightface,adaface,clip_iqa,clip_t')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--insightface-root', default='~/.insightface')
    p.add_argument('--adaface-repo', type=Path)
    p.add_argument('--adaface-checkpoint', type=Path)
    p.add_argument('--adaface-arch', default='ir_101', choices=['ir_50', 'ir_101'])
    p.add_argument('--clip-model', default='openai/clip-vit-large-patch14')
    a = p.parse_args()
    names = [s.strip() for s in a.metrics.split(',') if s.strip()]
    if not names or set(names) - {'insightface','adaface','clip_iqa','clip_t'}:
        p.error('Unknown or empty --metrics')
    face_needed = bool(set(names) & {'insightface','adaface'})
    if face_needed and (a.ref_dir is None or not a.ref_dir.is_dir()):
        p.error('Face metrics require --ref-dir')
    prompts = {}
    if a.prompts_file:
        prompts = dict(enumerate([s.strip() for s in a.prompts_file.read_text().splitlines()
                                  if s.strip() and not s.lstrip().startswith('#')], 1))
    if 'clip_t' in names and not prompts:
        p.error('CLIP-T requires --prompts-file')
    if 'adaface' in names and (not a.adaface_repo or not a.adaface_checkpoint):
        p.error('AdaFace requires --adaface-repo and --adaface-checkpoint')
    extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
    # Expected layout: gen_dir / condition / reference_id / 01_prompt.png
    samples = sorted(path for path in a.gen_dir.glob('*/*/*')
                     if path.is_file() and path.suffix.lower() in extensions)
    if not samples:
        p.error('No images found: expected gen_dir/condition/reference_id/image')
    app = ada = None
    if face_needed:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name='antelopev2', root=str(Path(a.insightface_root).expanduser()),
                           providers=['CUDAExecutionProvider','CPUExecutionProvider']
                           if a.device.startswith('cuda') else ['CPUExecutionProvider'])
        app.prepare(ctx_id=int(a.device.split(':')[1]) if ':' in a.device else
                    (0 if a.device.startswith('cuda') else -1), det_size=(640,640))
    if 'adaface' in names:
        sys.path.insert(0, str(a.adaface_repo.resolve()))
        from net import build_model
        ada = build_model(a.adaface_arch)
        state = torch.load(a.adaface_checkpoint, map_location='cpu', weights_only=True)['state_dict']
        state = {k.removeprefix('model.'): v for k,v in state.items() if k.startswith('model.')}
        ada.load_state_dict(state, strict=True)
        ada.eval().to(a.device)
    scorers = {}
    if 'clip_iqa' in names:
        scorers['clip_iqa'] = CLIPIqaMetric(a.device)
    if 'clip_t' in names:
        scorers['clip_t'] = CLIPTextMetric(a.clip_model, a.device)
    refs = {}
    if face_needed:
        for path in sorted(a.ref_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in extensions:
                if path.stem in refs:
                    p.error(f'Duplicate reference ID: {path.stem}')
                refs[path.stem] = path

    def embeddings(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read image: {path}')
        faces = app.get(image)
        if not faces:
            raise ValueError(f'No face detected: {path}')
        face = faces[0]
        result = {}
        if 'insightface' in names:
            result['insightface'] = face.normed_embedding
        if ada is not None:
            from insightface.utils import face_align
            aligned = face_align.norm_crop(image, landmark=face.kps)
            with torch.inference_mode():
                emb, _ = ada(to_adaface_input(aligned).to(a.device))
            result['adaface'] = F.normalize(emb, dim=1).squeeze().cpu().numpy()
        return result

    rows, cache = [], {}
    for path in samples:
        condition, ref_id = path.parent.parent.name, path.parent.name
        prefix = path.stem.split('_', 1)[0]
        prompt = prompts.get(int(prefix)) if prefix.isdigit() else None
        row = dict(condition=condition, ref_id=ref_id, gen_file=str(path), prompt=prompt)
        errors = []
        row.update({name: None for name in names})
        if face_needed:
            try:
                if ref_id not in refs:
                    raise ValueError(f'Reference missing: {ref_id}')
                if ref_id not in cache:
                    cache[ref_id] = embeddings(refs[ref_id])
                generated = embeddings(path)
                for name in generated:
                    row[name] = float(np.dot(cache[ref_id][name], generated[name]))
            except Exception as exc:
                errors.append(str(exc))
        for name, scorer in scorers.items():
            try:
                if name == 'clip_t' and not prompt:
                    raise ValueError('Missing prompt: filename must start with a 1-based index')
                value = scorer.score(prompt or '', str(path))
                if value is None or not math.isfinite(value):
                    raise ValueError('Non-finite or missing score')
                row[name] = value
            except Exception as exc:
                errors.append(f'{name}: {exc}')
        row['errors'] = '; '.join(errors)
        rows.append(row)
    summary = {}
    for condition in sorted({r['condition'] for r in rows}) + ['_overall']:
        selected = [r for r in rows if condition == '_overall' or r['condition'] == condition]
        summary[condition] = {'images': len(selected)}
        for name in names:
            values = [r[name] for r in selected if r[name] is not None and math.isfinite(r[name])]
            summary[condition][name] = dict(mean=sum(values)/len(values) if values else None,
                                           valid=len(values), failed=len(selected)-len(values))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir/'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (a.out_dir/'summary.json').write_text(json.dumps(dict(config=vars_serializable(a), results=summary), indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))
    if any(summary['_overall'][name]['valid'] == 0 for name in names):
        raise SystemExit('At least one metric has no valid scores; inspect scores.csv')


def vars_serializable(args):
    return {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}


if __name__ == '__main__':
    main()
