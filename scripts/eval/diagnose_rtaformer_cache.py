#!/usr/bin/env python3
"""Score variants of an RTAformer checkpoint's predicate outputs on a spatial-state cache.

Variants: the model itself; the object-class frequency baseline; family prior correction (one tau
per --family-tau); object-conditioned prior correction (every --object-tau x --lam x --bound).
Each gets R@20 / mR@20 (WC and NC, upstream evaluator), mR@20 over predicates with at least
--min-support test labels, the No-Constraint contradiction rate @20 and predicate ECE on pairs
matched to ground truth. One JSON line per variant goes to --out.

--eval-cache holdout scores the train-cache videos the checkpoint held out (finetune
--holdout-frac); priors always come from the train-cache videos the checkpoint trained on.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from m3sgg2.datasets.rtaformer_cache import CachedClipDataset, collate_cached
from m3sgg2.evaluation.action_genome import box_iou_matrix
from m3sgg2.evaluation.diagnostics import (
    contradiction_rate,
    expected_calibration_error,
    fit_temperature,
    mean_recall_min_support,
    suppress_contradictions,
)
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.pair_quality import PairQualityHead
from m3sgg2.models.one_stage.common.predicate_refiner import PredicateRefiner, box_depth_features
from m3sgg2.models.one_stage.common.prior_correction import FAMILIES, PredicatePrior
from m3sgg2.models.one_stage.rtaformer.evaluate_recall import BasicSceneGraphEvaluator
from m3sgg2.utils.device import resolve_device


def xyxy(b):
    return np.concatenate([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def forward(model, ds, device, heads=(), refiners=(), depth=None):
    keys = ("obj", "sub_b", "obj_b", "attn", "spatial", "contacting")
    names = [*keys, *(f"quality{i}" for i in range(len(heads)))]
    names += [f"ref{i}_{f}" for i in range(len(refiners)) for f in FAMILIES]
    parts = {k: [] for k in names}
    row = 0
    with torch.no_grad():
        for ins, rel, _ in DataLoader(ds, batch_size=16, collate_fn=collate_cached):
            o = model.forward_from_states(ins.to(device), rel.to(device), return_hidden=bool(heads or refiners))
            ex = None
            if depth is not None:
                ex = box_depth_features(torch.from_numpy(depth[row:row + len(ins)]).to(device),
                                        o["pred_sub_boxes"], o["pred_obj_boxes"])
            row += len(ins)
            for i, ref in enumerate(refiners):
                r = ref(o, ex if ref.num_extra else None)
                for f, key in zip(FAMILIES, ("pred_attn_logits", "pred_spatial_logits", "pred_contacting_logits")):
                    parts[f"ref{i}_{f}"].append((r[key][..., :-1] if f == "attn" else r[key]).float().cpu())
            for k, v in zip(keys, (o["pred_obj_logits"].softmax(-1)[..., :-1], o["pred_sub_boxes"],
                                   o["pred_obj_boxes"], o["pred_attn_logits"][..., :-1],
                                   o["pred_spatial_logits"], o["pred_contacting_logits"])):
                parts[k].append(v.float().cpu())
            for i, h in enumerate(heads):
                parts[f"quality{i}"].append(h(o["ins_hidden"], o["rel_hidden"]).sigmoid().float().cpu())
    return {k: torch.cat(v).numpy().astype(np.float64) for k, v in parts.items()}


def gt_labels(out, targets):
    """Per GT pair: the most confident query matching it (both IoU >= 0.5), as (frame, query) and labels."""
    rows, labels = [], {f: [] for f in FAMILIES}
    for r, t in enumerate(targets):
        gt = t["boxes"].numpy()
        if len(gt) < 2:
            continue
        o_iou = box_iou_matrix(xyxy(out["obj_b"][r]), xyxy(gt[1:]))
        s_iou = box_iou_matrix(xyxy(out["sub_b"][r]), xyxy(gt[:1]))[:, 0]
        best = o_iou.argmax(1)
        ok = (o_iou[np.arange(len(best)), best] >= 0.5) & (s_iou >= 0.5)
        # one query per GT pair: the most confident match; duplicates are trained as background
        conf = np.where(ok, out["obj"][r].max(-1), -1.0)
        q = np.array([np.argmax(np.where(best == g, conf, -1.0)) for g in np.unique(best[ok])], dtype=int)
        rows += [(r, i) for i in q]
        for f in FAMILIES:
            labels[f].append(t[f"{f}_labels"].numpy()[best[q]])
    return tuple(np.array(rows).T), {f: np.concatenate(v) for f, v in labels.items()}


def score(out, probs, targets, support, matched, min_support, pair_weight=None):
    """pair_weight [N, Q] multiplies each pair's object score (pair-quality re-ranking)."""
    n, q = out["obj"].shape[:2]
    obj_score, obj_label = out["obj"].max(-1), out["obj"].argmax(-1)
    if pair_weight is not None:
        obj_score = obj_score * pair_weight
    evs = {c: BasicSceneGraphEvaluator(constraint=c) for c in ("with", "no")}
    for r in range(n):
        p = {"pred_scores": np.concatenate([np.ones(q), obj_score[r]]),
             "pred_labels": np.concatenate([np.ones(q), obj_label[r]]),
             "pred_boxes": np.concatenate([out["sub_b"][r], out["obj_b"][r]]),
             "pair_idx": np.stack([np.arange(q), np.arange(q, 2 * q)], 1),
             "attention_distribution": probs["attn"][r], "spatial_distribution": probs["spatial"][r],
             "contacting_distribution": probs["contacting"][r]}
        for e in evs.values():
            e.evaluate_scene_graph([targets[r]], [p])
    res = {}
    for c, e in evs.items():
        with contextlib.redirect_stdout(io.StringIO()):
            stats = e.print_stats()
        cls = [100 * np.mean(v) if v else 0.0 for v in e.result_dict["sgdet_mean_recall_collect"][20]]
        res[c] = {"R@20": 100 * stats["R@20"], "mR@20": 100 * stats["mR@20"],
                  f"mR@20_min{min_support}": mean_recall_min_support(cls, support, min_support)}
    pair = obj_score[..., None] * np.concatenate([probs[f] for f in FAMILIES], -1)
    res["no"]["contradiction@20"] = 100 * contradiction_rate(pair, k=20)[0]
    rows, labels = matched
    res["ece"] = {f: expected_calibration_error(probs[f][rows], labels[f]) for f in FAMILIES}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--eval-cache", default="~/data/cache/rtaformer_vits/test", help="cache dir or 'holdout'")
    ap.add_argument("--train-cache", type=Path, default=Path("~/data/cache/rtaformer_vits/train").expanduser())
    ap.add_argument("--family-tau", type=float, nargs="*", default=[])
    ap.add_argument("--object-tau", type=float, nargs="*", default=[])
    ap.add_argument("--lam", type=float, nargs="*", default=[10.0])
    ap.add_argument("--bound", type=float, nargs="*", default=[0.0], help="0 = no bound")
    ap.add_argument("--frequency-baseline", action="store_true")
    ap.add_argument("--attn-temp", type=float, nargs="*", default=[], help="attention softmax temperatures")
    ap.add_argument("--fit-attn-temp", action="store_true", help="fit T on matched eval pairs (holdout)")
    ap.add_argument("--pair-head", type=Path, nargs="*", default=[], help="train_pair_quality.py outputs")
    ap.add_argument("--alpha", type=float, nargs="*", default=[1.0], help="pair score x quality^alpha")
    ap.add_argument("--refiner", type=Path, nargs="*", default=[], help="train_predicate_refiner.py outputs")
    ap.add_argument("--eval-videos", type=Path,
                    help="score only the eval_videos of a train_predicate_refiner.py --fold output")
    ap.add_argument("--depth", type=Path, help="depth.npy of the eval cache (train cache's for holdout)")
    ap.add_argument("--exclusion", type=float, nargs="*", default=[],
                    help="also score every variant with contradictions scaled by these factors")
    ap.add_argument("--min-support", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, _, _ = build_one_stage_model("rtaformer", stage="temporal", backbone="vit_small_patch14_dinov2",
                                        pretrained_backbone=False, num_ref_frames=4, device=str(device))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ck.get("model", ck).items()})
    model.to(device).eval()

    train = CachedClipDataset(args.train_cache, num_ref_frames=4)
    held = set(ck.get("holdout_videos", []))
    in_held = [str(v) in held for v in train.index["video_ids"]]
    prior = PredicatePrior.from_targets([t for t, h in zip(train.targets, in_held) if not h])
    if args.eval_cache == "holdout":
        rows = [r for r, h in enumerate(in_held) if h]
        if not rows:
            raise ValueError("checkpoint has no held-out videos")
        ds, targets = Subset(train, rows), [train.targets[r] for r in rows]
    else:
        ds = CachedClipDataset(Path(args.eval_cache).expanduser(), num_ref_frames=4)
        targets, rows = ds.targets, None
        if args.eval_videos:
            keep = set(torch.load(args.eval_videos, map_location="cpu", weights_only=False)["eval_videos"])
            rows = [r for r, v in enumerate(ds.index["video_ids"]) if str(v) in keep]
            ds, targets = Subset(ds, rows), [ds.targets[r] for r in rows]
    support = sum(np.concatenate([t[f"{f}_labels"].numpy().sum(0) for f in FAMILIES]) for t in targets)

    heads = []
    for path in args.pair_head:
        h = PairQualityHead()
        h.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["head"])
        heads.append(h.to(device).eval())
    refiners = []
    for path in args.refiner:
        rk = torch.load(path, map_location="cpu", weights_only=False)
        ref = PredicateRefiner(use_states=rk["use_states"], num_extra=rk["num_extra"])
        ref.load_state_dict(rk["refiner"])
        refiners.append(ref.to(device).eval())
    depth = None
    if args.depth:
        depth = np.load(args.depth).astype(np.float32)
        if rows is not None:
            depth = depth[rows]
    out = forward(model, ds, device, heads, refiners, depth)
    matched = gt_labels(out, targets)
    obj_label = out["obj"].argmax(-1)
    logits = {f: out[f] for f in FAMILIES}

    def probs_of(z):
        return {"attn": softmax(z["attn"]), "spatial": 1 / (1 + np.exp(-z["spatial"])),
                "contacting": 1 / (1 + np.exp(-z["contacting"]))}

    variants = [("model", {}, probs_of(logits))]
    if args.frequency_baseline:
        variants.append(("frequency", {}, {f: prior.frequency(f, obj_label) for f in FAMILIES}))
    for tau in args.family_tau:
        variants.append(("family", {"tau": tau}, probs_of(prior.adjust(logits, obj_label, tau))))
    for tau, lam, bound in itertools.product(args.object_tau, args.lam, args.bound):
        z = prior.adjust(logits, obj_label, tau, lam=lam, bound=bound or None)
        variants.append(("object", {"tau": tau, "lam": lam, "bound": bound}, probs_of(z)))

    for i, path in enumerate(args.refiner):
        z = {f: out[f"ref{i}_{f}"] for f in FAMILIES}
        variants.append(("refiner", {"refiner": path.name}, probs_of(z)))
        for tau in args.family_tau:
            variants.append(("refiner+family", {"refiner": path.name, "tau": tau},
                             probs_of(prior.adjust(z, obj_label, tau))))
    temps = list(args.attn_temp)
    if args.fit_attn_temp:
        rows, labels = matched
        temps.append(fit_temperature(logits["attn"][rows], labels["attn"]))
        print(f"fitted attention T = {temps[-1]:.2f}")
    for t in temps:
        scaled = {**logits, "attn": logits["attn"] / t}
        variants.append(("attn-temp", {"T": t}, probs_of(scaled)))
        for tau in args.family_tau:  # prior shift on the temperature-scaled logits
            variants.append(("family+temp", {"tau": tau, "T": t}, probs_of(prior.adjust(scaled, obj_label, tau))))
    sizes = [out[f].shape[-1] for f in FAMILIES]
    for factor, (name, params, probs) in itertools.product(args.exclusion, list(variants)):
        cut = np.split(suppress_contradictions(np.concatenate([probs[f] for f in FAMILIES], -1), factor),
                       np.cumsum(sizes)[:-1], -1)
        variants.append((name + "+excl", {**params, "excl": factor}, dict(zip(FAMILIES, cut))))

    variants = [(*v, None) for v in variants]
    for path, alpha in itertools.product(range(len(heads)), args.alpha):
        variants.append(("pair-head", {"head": args.pair_head[path].name, "alpha": alpha},
                         probs_of(logits), out[f"quality{path}"] ** alpha))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        for name, params, probs, weight in variants:
            res = score(out, probs, targets, support, matched, args.min_support, weight)
            line = {"checkpoint": str(args.checkpoint), "eval": args.eval_cache, "variant": name, **params, **res}
            fh.write(json.dumps(line) + "\n")
            w, c = res["with"], res["no"]
            print(f"{name:14} {json.dumps(params):44} WC {w['R@20']:.2f}/{w['mR@20']:.2f}"
                  f" ({w[f'mR@20_min{args.min_support}']:.2f}) NC {c['R@20']:.2f}/{c['mR@20']:.2f}"
                  f" contra {c['contradiction@20']:.2f}% ECE " + " ".join(f"{v:.3f}" for v in res["ece"].values()),
                  flush=True)


if __name__ == "__main__":
    main()
