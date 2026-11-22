# src/inference/predict_single_image.py
# Run the trained model on ONE image and print the prediction JSON (schema dermassist.prediction.v2) to stdout,
# so it can be piped straight into the decision layer:
#
#   python src/inference/predict_single_image.py --image lesion.jpg --checkpoint models/P2b_seed0_best.pt \
#          --temperature-file models/temperature_calibration.pt --gradcam | python src/decision/decision_layer.py --pretty
#
# Probabilities = softmax((TTA-mean logits + mel_bias * e_mel) / T). Grad-CAM (layer4) is computed on a single
# un-flipped forward pass. Logs go to stderr so stdout stays clean JSON.

import argparse, io, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageEnhance

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "explainability"))
from dermassist_model import CLASSES, IMG, load_model, load_calibration, preprocess, to_tensor, tta_logits, calibrate

HIGH_RISK = ["mel", "bcc", "akiec", "scc"]


def log(msg): print(msg, file=sys.stderr)


def parse_args():
    p = argparse.ArgumentParser(description="Single-image DermAssist prediction -> calibrated probabilities JSON.")
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--temperature-file", required=True)
    p.add_argument("--img-size", type=int, default=IMG)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--pretty", action="store_true")
    p.add_argument("--no-tta", action="store_true", help="single forward pass instead of 4-flip TTA")
    p.add_argument("--gradcam", action="store_true")
    p.add_argument("--gradcam-target-layer", default="layer4")
    p.add_argument("--gradcam-target-class", action="append", default=[])
    p.add_argument("--gradcam-output-dir", default="outputs/explainability")
    p.add_argument("--lesion-mask", default=None)
    p.add_argument("--gradcam-high-risk-classes", nargs="+", default=HIGH_RISK)
    p.add_argument("--gradcam-high-risk-top-k", type=int, default=3)
    p.add_argument("--gradcam-high-risk-threshold", type=float, default=0.20)
    p.add_argument("--stability-check", action="store_true",
                   help="re-run on 4 mild perturbations (noise, brightness x0.8 / x1.2, JPEG q40) and report prediction + Grad-CAM stability")
    return p.parse_args()


def select_gradcam_targets(args, probs, top_idx):
    """top-1 + high-risk classes in top-k above the threshold + explicit --gradcam-target-class."""
    targets = {}

    def add(i, reason):
        t = targets.setdefault(CLASSES[i], {"class_name": CLASSES[i], "class_index": i, "probability": probs[i], "selection_reasons": []})
        if reason not in t["selection_reasons"]: t["selection_reasons"].append(reason)

    add(top_idx[0], "top1_prediction")
    k = max(1, min(args.gradcam_high_risk_top_k, len(CLASSES)))
    for i in sorted(range(len(probs)), key=lambda j: -probs[j])[:k]:
        if CLASSES[i] in args.gradcam_high_risk_classes and probs[i] >= args.gradcam_high_risk_threshold:
            add(i, f"high_risk_top_{k}_probability_gte_{args.gradcam_high_risk_threshold:.2f}")
    for name in args.gradcam_target_class:
        if name not in CLASSES: raise ValueError(f"Grad-CAM target class '{name}' not in {CLASSES}")
        add(CLASSES.index(name), "explicit_user_requested_target")
    return list(targets.values())


def stability_check(model, pil, T, beta, top1, cam_fn, device, use_tta):
    """Mild perturbations: noise sigma 0.03, brightness x0.8, x1.2, JPEG q40. Compares top-1 and the Grad-CAM map (SSIM)."""
    from skimage.metrics import structural_similarity as ssim
    rng = np.random.default_rng(0)
    a0 = np.asarray(pil.convert("RGB"))

    def jpeg(a):
        buf = io.BytesIO(); Image.fromarray(a).save(buf, "JPEG", quality=40); return np.asarray(Image.open(buf).convert("RGB"))

    perts = {"noise_0.03": lambda a: np.clip(a + rng.normal(0, 0.03 * 255, a.shape), 0, 255).astype(np.uint8),
             "brightness_0.8": lambda a: np.asarray(ImageEnhance.Brightness(Image.fromarray(a)).enhance(0.8)),
             "brightness_1.2": lambda a: np.asarray(ImageEnhance.Brightness(Image.fromarray(a)).enhance(1.2)),
             "jpeg_q40": jpeg}
    cam0 = cam_fn(to_tensor(pil).to(device), top1)
    rows = []
    for name, f in perts.items():
        x = to_tensor(Image.fromarray(f(a0))).to(device)
        with torch.no_grad():
            z = tta_logits(model, x) if use_tta else model(x)
        pr = calibrate(z, T, beta)[0]
        cam = cam_fn(x, top1)
        rows.append({"perturbation": name, "top1_unchanged": bool(int(pr.argmax()) == top1),
                     "top1_probability": float(pr[top1]), "gradcam_ssim": float(ssim(cam0, cam, data_range=1.0))})
    return {"perturbations": rows,
            "all_top1_unchanged": all(r["top1_unchanged"] for r in rows),
            "mean_gradcam_ssim": float(np.mean([r["gradcam_ssim"] for r in rows]))}


def main():
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")
    if not os.path.exists(args.image): raise FileNotFoundError(f"Image file not found: {args.image}")

    model = load_model(args.checkpoint, device)
    T, beta = load_calibration(args.temperature_file)
    x = preprocess(args.image, args.img_size).to(device)

    with torch.no_grad():
        logits = model(x) if args.no_tta else tta_logits(model, x)
    probs = calibrate(logits, T, beta)[0].cpu().tolist()
    top_idx = sorted(range(len(probs)), key=lambda i: -probs[i])[:max(1, min(args.top_k, len(probs)))]

    explain, stability = None, None
    if args.gradcam or args.stability_check:
        from gradcam_utils import GradCAM, get_module_by_name, generate_gradcam_artifacts

    if args.gradcam:
        items = []
        for t in select_gradcam_targets(args, probs, top_idx):
            art = generate_gradcam_artifacts(model=model, input_tensor=x, original_image_path=args.image,
                                             target_class_index=int(t["class_index"]), target_class_name=t["class_name"],
                                             target_layer_name=args.gradcam_target_layer, output_dir=args.gradcam_output_dir,
                                             lesion_mask_path=args.lesion_mask)
            art["target_probability"] = float(t["probability"]); art["selection_reasons"] = t["selection_reasons"]
            items.append(art)
        explain = {"method": "grad_cam_multi", "items": items,
                   "primary_target_class_name": items[0]["target_class_name"],
                   "selection_policy": {"include_top1": True, "high_risk_classes": args.gradcam_high_risk_classes,
                                        "high_risk_top_k": args.gradcam_high_risk_top_k,
                                        "high_risk_threshold": args.gradcam_high_risk_threshold,
                                        "explicit_target_classes": args.gradcam_target_class,
                                        "target_layer": args.gradcam_target_layer}}

    if args.stability_check:
        def cam_fn(inp, cls):
            return GradCAM(model, get_module_by_name(model, args.gradcam_target_layer)).generate(inp, cls)
        stability = stability_check(model, Image.open(args.image), T, beta, top_idx[0], cam_fn, device, not args.no_tta)

    out = {"schema_version": "dermassist.prediction.v2",
           "image_path": str(Path(args.image)), "checkpoint_path": str(Path(args.checkpoint)),
           "temperature": T, "mel_bias": beta, "tta": not args.no_tta, "class_names": CLASSES,
           "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
           "model_top1": {"class_name": CLASSES[top_idx[0]], "probability": float(probs[top_idx[0]])},
           "top_k": [{"class_name": CLASSES[i], "probability": float(probs[i])} for i in top_idx],
           "explainability": explain, "stability": stability}
    print(json.dumps(out, indent=2 if args.pretty else None))   # stdout = JSON only (pipe into decision_layer.py)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": str(exc), "script": "predict_single_image.py"}, indent=2), file=sys.stderr)
        sys.exit(1)
