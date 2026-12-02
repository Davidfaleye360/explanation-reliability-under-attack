"""Regenerate the attacked images behind the deceptive explanations, check them against the saved results, and draw galleries.

The pipeline does not store its 45,779 attacked images, so this script re-runs each of the six attack configurations
with the same seed and batch order, then verifies that the attacked predictions match the saved per-image table and
that the Grad-CAM SSIM of every image it draws matches the saved value. It refuses to draw if they do not.

It also records how large each attack's perturbation is (L2 norm and share of pixel values moved by the full epsilon).
That is a post-hoc diagnostic added after the main results; it is not one of the project's similarity metrics.

Outputs:
  results/gallery/deceptive_cases_part{1,2}_n9000.png  every distinct image whose explanation reached the locked threshold
                                                      (ten images, most similar first, five per file)
  results/gallery/least_similar_n9000.png  the six distinct images with the least similar attacked explanation
  results/tables/perturbation_size_n9000.csv         perturbation size per configuration (successful attacks only)
  results/tables/regeneration_check_n9000.json       proof that the regenerated attacks match the saved results

Usage:
    python -m src.deceptive_gallery --device mps
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.attacks import ATTACK_SEED, attack_configs, build_attack, generate_adversarial, load_evaluation_split
from src.calibration import gradcam_heatmaps, load_test_set_01
from src.metrics import ssim_batch
from src.model import NormalizedModel, load_trained_model
from src.pipeline import load_locked_threshold, overlay, predict
from src.train import CHECKPOINT_DIR, CIFAR10_MEAN, CIFAR10_STD, ROOT

TABLES_DIR = ROOT / "results" / "tables"
GALLERY_DIR = ROOT / "results" / "gallery"
SSIM_TOLERANCE = 1e-3
IMAGE_VALUES = 3 * 32 * 32


def draw_rows(rows, class_names, threshold, path):
    """One row per example: clean image, clean Grad-CAM, attacked image, attacked Grad-CAM.

    Sized for a 7.5-inch-wide page so that text stays readable in the report and on slides.
    Each row dict has clean_image, adv_image, clean_heatmap, adv_heatmap, label, adv_pred, attack, epsilon, ssim, note.
    """
    fig, axes = plt.subplots(len(rows), 4, figsize=(7.5, 2.1 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        panels = [
            (row["clean_image"].permute(1, 2, 0).numpy(), f"clean: {class_names[row['label']]}"),
            (overlay(row["clean_image"], row["clean_heatmap"]), "clean Grad-CAM"),
            (row["adv_image"].permute(1, 2, 0).numpy(), f"attacked: {class_names[row['adv_pred']]}"),
            (overlay(row["adv_image"], row["adv_heatmap"]),
             f"{row['attack']} eps={row['epsilon']}  SSIM={row['ssim']:.3f}\n"
             f"{'deceptive' if row['ssim'] >= threshold else 'not deceptive'}"),
        ]
        for c, (picture, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(picture)
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        if row.get("note"):
            axes[r, 3].set_xlabel(row["note"], fontsize=7)
    fig.tight_layout(h_pad=1.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    threshold = load_locked_threshold()
    raw_model, checkpoint = load_trained_model(CHECKPOINT_DIR / "resnet18_cifar10.pt", device)
    attack_model = NormalizedModel(raw_model, CIFAR10_MEAN, CIFAR10_STD).to(device).eval()
    images, labels = load_evaluation_split(None)
    class_names = load_test_set_01().classes
    clean_pred = predict(attack_model, images, device)

    saved = pd.read_csv(TABLES_DIR / "pipeline_n9000_per_image.csv")
    saved["epsilon"] = saved["epsilon"].round(4)
    deceptive = saved[saved["ssim"] >= threshold]
    best_per_image = deceptive.sort_values("ssim", ascending=False).drop_duplicates(["label", "subset_position"])
    least_distinct = saved.sort_values("ssim").drop_duplicates(["label", "subset_position"]).head(6)
    print(f"{len(deceptive)} deceptive rows from {len(best_per_image)} distinct images; "
          f"{len(least_distinct)} least-similar distinct images")

    picked, check_rows, size_rows = {}, [], []
    for name, eps in attack_configs():
        torch.manual_seed(ATTACK_SEED)
        attack = build_attack(name, attack_model, eps)
        adv_images, adv_pred, max_linf = generate_adversarial(attack, images, labels, device, eps)
        success = ((clean_pred == labels) & (adv_pred != labels)).numpy()

        mine = saved[(saved["attack"] == name) & (saved["epsilon"] == round(eps, 4))]
        positions = mine["subset_position"].to_numpy()
        positions_match = bool(np.array_equal(np.nonzero(success)[0], positions))
        preds_match = bool(np.array_equal(adv_pred.numpy()[positions], mine["adv_pred"].to_numpy()))

        delta = (adv_images - images)[torch.from_numpy(success)]
        l2 = delta.flatten(1).norm(dim=1)
        full = (delta.abs() >= 0.99 * eps).float().flatten(1).mean(dim=1)
        size_rows.append({
            "attack": name, "epsilon": eps, "successful_images": int(success.sum()),
            "mean_l2": float(l2.mean()), "median_l2": float(l2.median()),
            "l2_if_every_value_moved_by_eps": float(eps * np.sqrt(IMAGE_VALUES)),
            "mean_share_of_values_moved_by_full_eps": float(full.mean()), "max_linf": max_linf,
        })

        need = pd.concat([best_per_image[(best_per_image["attack"] == name) & (best_per_image["epsilon"] == round(eps, 4))],
                          least_distinct[(least_distinct["attack"] == name) & (least_distinct["epsilon"] == round(eps, 4))]])
        diffs = []
        if len(need):
            pos = need["subset_position"].to_numpy()
            clean_hm = gradcam_heatmaps(raw_model, images[pos], device)
            adv_hm = gradcam_heatmaps(raw_model, adv_images[pos], device)
            ssim = ssim_batch(clean_hm, adv_hm)
            for i, (_, saved_row) in enumerate(need.iterrows()):
                diffs.append(abs(float(ssim[i]) - float(saved_row["ssim"])))
                picked[(name, round(eps, 4), int(saved_row["subset_position"]))] = {
                    "clean_image": images[pos[i]], "adv_image": adv_images[pos[i]], "clean_heatmap": clean_hm[i],
                    "adv_heatmap": adv_hm[i], "label": int(labels[pos[i]]), "adv_pred": int(adv_pred[pos[i]]),
                    "attack": name, "epsilon": eps, "ssim": float(ssim[i]),
                }
        check_rows.append({
            "attack": name, "epsilon": eps, "saved_successful_attacks": int(len(mine)),
            "regenerated_successful_attacks": int(success.sum()), "same_images_attacked": positions_match,
            "same_attacked_predictions": preds_match, "images_drawn_or_checked": len(diffs),
            "max_abs_ssim_difference": float(max(diffs)) if diffs else None,
        })
        print(f"{name:5s} eps={eps:.2f} | same images: {positions_match} | same predictions: {preds_match} | "
              f"max SSIM diff on checked rows: {max(diffs) if diffs else float('nan'):.2e} | mean L2 {float(l2.mean()):.3f}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(size_rows).to_csv(TABLES_DIR / "perturbation_size_n9000.csv", index=False)
    (TABLES_DIR / "regeneration_check_n9000.json").write_text(json.dumps({
        "attack_seed": ATTACK_SEED, "checkpoint_epoch": int(checkpoint["epoch"]), "ssim_tolerance": SSIM_TOLERANCE,
        "configurations": check_rows}, indent=2))

    worst = max(r["max_abs_ssim_difference"] or 0.0 for r in check_rows)
    if worst > SSIM_TOLERANCE or not all(r["same_images_attacked"] and r["same_attacked_predictions"] for r in check_rows):
        raise RuntimeError(f"Regenerated attacks do not reproduce the saved results (worst SSIM difference {worst:.2e}); galleries not drawn")

    also = {}
    for key, g in deceptive.groupby(["label", "subset_position"]):
        also[key] = "; ".join(f"{a} " + ", ".join(str(e) for e in sub["epsilon"]) for a, sub in g.groupby("attack", sort=False))
    deceptive_rows = []
    for _, r in best_per_image.iterrows():
        row = dict(picked[(r["attack"], r["epsilon"], int(r["subset_position"]))])
        row["note"] = "deceptive in: " + also[(r["label"], r["subset_position"])]
        deceptive_rows.append(row)
    draw_rows(deceptive_rows[:5], class_names, threshold, GALLERY_DIR / "deceptive_cases_part1_n9000.png")
    draw_rows(deceptive_rows[5:], class_names, threshold, GALLERY_DIR / "deceptive_cases_part2_n9000.png")

    least_rows = [picked[(r["attack"], r["epsilon"], int(r["subset_position"]))] for _, r in least_distinct.iterrows()]
    draw_rows(least_rows, class_names, threshold, GALLERY_DIR / "least_similar_n9000.png")
    print(f"Saved galleries to {GALLERY_DIR} and tables to {TABLES_DIR}")
    print(pd.DataFrame(size_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
