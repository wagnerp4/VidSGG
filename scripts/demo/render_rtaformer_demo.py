#!/usr/bin/env python3
"""Render RTAformer scene-graph predictions on one Action Genome test clip as an animated GIF.

For every annotated frame of the chosen test video, the model predicts scene-graph triplets
(person --predicate--> object). The top-K triplets are drawn on the frame and written to JSON
next to the GIF, so the predictions can be checked without the image.

Example (temporal ViT-B checkpoint, clip chosen by scripts/demo/select_demo_clip.py):
    python scripts/demo/render_rtaformer_demo.py \
        --ag-path /home/philipp/data/action_genome \
        --checkpoint /mnt/f/DATA/VIDEO/checkpoints/rtaformer/temporal_ViT-B.pth \
        --backbone vit_base_patch14_dinov2 --video frames/VW4UD.mp4 \
        --out-gif assets/demo_rtaformer_vitb.gif --out-json results/demo/VW4UD_predictions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

from m3sgg2.datasets.action_genome_meta import (
    AG_ATTENTION_PREDICATES,
    AG_CONTACTING_PREDICATES,
    AG_OBJECT_CLASSES,
    AG_SPATIAL_PREDICATES,
)
from m3sgg2.datasets.coco_ag.ag_multi import build as build_ag_multi
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.misc_multi import collate_fn as collate_multi
from m3sgg2.utils.device import resolve_device

PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240)]


def cxcywh_to_xyxy(box: list[float]) -> list[float]:
    cx, cy, w, h = box
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def decode_triplets(pred: dict, top_k: int, min_score: float) -> list[dict]:
    """Turn one frame of PostProcessDSGG output into ranked (subject, predicate, object) triplets.

    Layout of the output (see PostProcessDSGG): the first N boxes are subjects (person), the next N
    are objects, and pair k is (subject k, object N + k). Each pair gets one attention score and
    independent spatial / contacting scores; a triplet scores predicate probability x object score.
    """
    pair_idx = pred["pair_idx"]
    n = pair_idx.shape[0]
    boxes = pred["pred_boxes"]
    labels = pred["pred_labels"]
    obj_scores = pred["pred_scores"]
    attn = pred["attention_distribution"]
    spatial = pred["spatial_distribution"]
    contact = pred["contacting_distribution"]

    candidates = []
    for k in range(n):
        obj_idx = n + k
        obj_cls = int(labels[obj_idx])
        if obj_cls <= 1:  # __background__ or person as object: not a scene-graph object
            continue
        obj_name = AG_OBJECT_CLASSES[obj_cls]
        score_obj = float(obj_scores[obj_idx])
        for name, p in (
            [(AG_ATTENTION_PREDICATES[int(attn[k].argmax())], float(attn[k].max()))]
            + [(AG_SPATIAL_PREDICATES[j], float(spatial[k, j])) for j in range(spatial.shape[1])]
            + [(AG_CONTACTING_PREDICATES[j], float(contact[k, j])) for j in range(contact.shape[1])]
        ):
            score = p * score_obj
            if score >= min_score:
                candidates.append(
                    {
                        "subject": "person",
                        "predicate": name,
                        "object": obj_name,
                        "score": round(score, 4),
                        "subject_box": boxes[k].tolist(),
                        "object_box": boxes[obj_idx].tolist(),
                    }
                )
    candidates.sort(key=lambda t: -t["score"])
    return candidates[:top_k]


def draw_frame(img: Image.Image, triplets: list[dict], font: ImageFont.ImageFont) -> Image.Image:
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    objects: dict[str, tuple] = {}
    for t in triplets:
        color = PALETTE[len(objects) % len(PALETTE)]
        key = t["object"]
        if key not in objects:
            objects[key] = color
            x0, y0, x1, y1 = cxcywh_to_xyxy(t["object_box"])
            draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=color, width=3)
            draw.text((x0 * w + 3, max(y0 * h - 14, 0)), key, fill=color, font=font)
    if triplets:
        person = cxcywh_to_xyxy(triplets[0]["subject_box"])
        draw.rectangle([person[0] * w, person[1] * h, person[2] * w, person[3] * h], outline=(255, 255, 255), width=3)
    lines = [f'{t["subject"]} {t["predicate"]} {t["object"]}  {t["score"]:.2f}' for t in triplets]
    pad = 6
    line_h = 16
    box_h = pad * 2 + line_h * max(len(lines), 1)
    draw.rectangle([0, 0, w, box_h], fill=(0, 0, 0, 170))
    for i, line in enumerate(lines):
        draw.text((pad, pad + i * line_h), line, fill=(255, 255, 255), font=font)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Render RTAformer scene graphs on one AG test clip")
    parser.add_argument("--ag-path", type=Path, default=Path("/home/philipp/data/action_genome"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone", default="vit_base_patch14_dinov2")
    parser.add_argument("--num-ref-frames", type=int, default=4)
    parser.add_argument("--video", required=True, help="Test video name as in ag_test_coco_style.json, e.g. frames/VW4UD.mp4")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--frame-ms", type=int, default=250)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-gif", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Device: {device} | Backbone: {args.backbone} | Checkpoint: {args.checkpoint}")

    model, _, postprocessors = build_one_stage_model(
        "rtaformer",
        stage="temporal",
        backbone=args.backbone,
        pretrained_backbone=False,
        enc_layers=6,
        dec_layers_hopd=6,
        dec_layers_interaction=6,
        num_queries=100,
        num_ref_frames=args.num_ref_frames,
        use_nms_filter=False,
        device=str(device),
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint does not match backbone {args.backbone}: missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device).eval()

    ds_args = SimpleNamespace(
        ag_path=str(args.ag_path),
        num_ref_frames=args.num_ref_frames,
        backbone=args.backbone,
        eval=True,
    )
    dataset = build_ag_multi("val", ds_args)
    prefix = args.video.rstrip("/") + "/"
    indices = []
    for idx, img_id in enumerate(dataset.ids):
        info = dataset.coco.loadImgs(img_id)[0]
        if info["file_name"].startswith(prefix):
            indices.append((info["frame_id"], idx))
    indices = [idx for _, idx in sorted(indices)]
    if not indices:
        raise ValueError(f"No annotated frames for {args.video} in the test annotations")
    print(f"{args.video}: {len(indices)} annotated frames")

    loader = DataLoader(Subset(dataset, indices), batch_size=2, shuffle=False, num_workers=2, collate_fn=collate_multi)
    font = ImageFont.load_default()
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        pass

    frames_out: list[Image.Image] = []
    predictions: list[dict] = []
    pos = 0
    with torch.no_grad():
        for samples, targets in loader:
            outputs = model(samples.to(device))
            orig_sizes = torch.stack([t["orig_size"] for t in targets], dim=0).to(device)
            results = postprocessors["dsgg"](outputs, orig_sizes)
            for res in results:
                info = dataset.coco.loadImgs(dataset.ids[indices[pos]])[0]
                pos += 1
                img_path = args.ag_path / info["file_name"]
                img = Image.open(img_path)
                triplets = decode_triplets(res, args.top_k, args.min_score)
                frames_out.append(draw_frame(img, triplets, font).quantize(colors=128))
                predictions.append(
                    {
                        "file_name": info["file_name"],
                        "frame_id": info["frame_id"],
                        "triplets": [
                            {k: t[k] for k in ("subject", "predicate", "object", "score")} for t in triplets
                        ],
                    }
                )
            print(f"  rendered {pos}/{len(indices)}", flush=True)

    args.out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames_out[0].save(
        args.out_gif,
        save_all=True,
        append_images=frames_out[1:],
        duration=args.frame_ms,
        loop=0,
        optimize=True,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"video": args.video, "checkpoint": str(args.checkpoint), "backbone": args.backbone,
                    "frames": predictions}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved GIF {args.out_gif} ({args.out_gif.stat().st_size / 1e6:.1f} MB) and {args.out_json}")


if __name__ == "__main__":
    main()
