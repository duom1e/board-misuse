"""Check whether additional fixed-camera board reports localize the visible board."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from compare_frozen_weights import iou, read_images, read_json


def main():
    out = Path(__file__).resolve().parent
    source_dir = out.parent / "occlusion_events_20261205"
    project = out.parents[2]
    source = read_json(source_dir / "fixed_partial_source.json")
    admitted_path = out / "low_confidence_ablation.json"
    ablation = read_json(admitted_path)
    labels = {
        "source_id": source["video_id"],
        "source_sha256": source["sha256"],
        "note": "Approximate visible wood-board box from original frames, manually reviewed after the detection replay. Red plastic basket, blade and countertop excluded. All eight frames are in fixed camera geometry. Tighter/wider boxes quantify +/-12 pixel label sensitivity.",
        "reference_by_frame": {f: [386, 291, 855, 533] for f in [1680, 1692, 1710, 1722, 1734, 1770, 1776, 1782]},
        "pixel_uncertainty": 12,
    }
    results = {}
    for model, cases in ablation["admitted_boxes"].items():
        results[model] = {}
        for method, rows in cases["fixed_partial"].items():
            by_frame = {row["frame"]: row["eligible_xyxy"] for row in rows}
            checks = {}
            for f, ref in labels["reference_by_frame"].items():
                variants = [ref, [ref[0]+12, ref[1]+12, ref[2]-12, ref[3]-12],
                            [ref[0]-12, ref[1]-12, ref[2]+12, ref[3]+12]]
                by_perturbation = [
                    max((iou(c, target) for c in by_frame[f]), default=0.0)
                    for target in variants
                ]
                checks[f] = {"nominal_iou": by_perturbation[0], "iou_range": [min(by_perturbation), max(by_perturbation)]}
            results[model][method] = checks
    review = {
        "labels": labels,
        "low_confidence_ablation_sha256": hashlib.sha256(admitted_path.read_bytes()).hexdigest(),
        "checks": results,
    }
    (out / "fixed_basket_localization_check.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_file), 22)
    plot_frames = [1680, 1770]
    candidates = {r["frame"]: r["eligible_xyxy"] for r in ablation["admitted_boxes"]["candidate"]["fixed_partial"]["ungated_low_area_limited"]}
    canvas = Image.new("RGB", (1300, 450), "#f1f4f7")
    draw = ImageDraw.Draw(canvas)
    draw.text((17, 9), "降低置信度后的固定机位定位   绿框为人工参考，橙框为模型候选", font=font, fill="#1c303f")
    for col, (f, bgr) in enumerate(zip(plot_frames, read_images(project / source["source"], plot_frames))):
        img = Image.fromarray(bgr[:, :, ::-1])
        overlay = ImageDraw.Draw(img)
        overlay.rectangle(labels["reference_by_frame"][f], outline="#32fb93", width=6)
        for box in candidates[f]:
            overlay.rectangle(box, outline="#ff8c44", width=6)
        img.thumbnail((628, 354))
        x = 17 + col * 643
        canvas.paste(img, (x, 49))
        datum = results["candidate"]["ungated_low_area_limited"][f]
        draw.text((x, 409), f'F{f}   近似 IoU {datum["nominal_iou"]:.2f}', font=font, fill="#243a49")
    canvas.save(out / "固定机位低分候选复核.jpg", quality=94)
    print(json.dumps(results["candidate"]["ungated_low_area_limited"], ensure_ascii=False))


if __name__ == "__main__":
    main()
