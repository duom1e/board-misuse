"""Posthoc output-format ablation on the same automatically selected food boxes."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from run_transition import HERE, KNOWN, load_locked, read, sha, write
from infer_transition import MODEL_PATH, resized

PROMPT = (
    "For the food marked by the magenta rectangle in the last image, choose the visible current support. "
    "Previous images are context for the same food only. Current frame decides. "
    "A: held by a hand or utensil with a visible gap from the cutting board and any container. "
    "B: visibly supported directly by a cutting board. "
    "C: visibly supported by a bowl, plate or tray. "
    "D: support is unclear, hidden or ambiguous. A hand touching the food does not prove it is suspended. "
    "Output only one uppercase letter A, B, C, or D.\nAnswer:"
)
OPTIONS = {"A": "held", "B": "board", "C": "container", "D": "unknown"}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-misses", action="store_true", help="Use manual food boxes only on strict misses.")
    args = parser.parse_args()
    out = HERE / ("choice_manual_box_diagnostic.json" if args.oracle_misses else "choice_ablation.json")
    processor = AutoProcessor.from_pretrained(str(MODEL_PATH), local_files_only=True)
    tok = processor.tokenizer
    # Force only unambiguous single-token answers via next-token ranking, without generation.
    tokens = {}
    for letter in OPTIONS:
        bare_id = tok.encode(letter, add_special_tokens=False)
        spaced_id = tok.encode(" " + letter, add_special_tokens=False)
        tokens[letter] = sorted({v[0] for v in (bare_id, spaced_id) if len(v) == 1})
        assert tokens[letter], letter
    ids = sum((tokens[letter] for letter in OPTIONS), [])
    assert len(ids) == len(set(ids))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    scope = ("Posthoc manual-box diagnostic for missed known anchors only; no automatic localization claim."
             if args.oracle_misses else "Posthoc same-sample format ablation on matched automatic boxes without a cue.")
    output = {"scope": scope, "prompt": PROMPT,
              "option_token_ids": tokens, "script_sha256": sha(Path(__file__)), "stage": "in_progress",
              "source_inference_sha256": {}, "rows": []}
    for camera in ("fixed", "moving"):
        truth, manifest, mp, ip = load_locked(camera)
        inf = read(ip)
        assert inf["stage"] == "complete" and inf["manifest_sha256"] == sha(mp)
        output["source_inference_sha256"][camera] = sha(ip)
        refs = {(e["id"], a["frame"]): a["state"] for e in truth["episodes"] for a in e["anchors"]}
        requests = inf["semantics"]
        if args.oracle_misses:
            matched = {(r["episode"], r["frame"]) for r in requests}
            requests = [
                {"episode": e["id"], "frame": a["frame"], "video": e["source_id"], "arm": arm,
                 "auto_food_box": a["food_box"],
                 "history_frames": manifest["history_frames"][e["id"]][str(a["frame"])] if arm == "semantic_history" else []}
                for e in truth["episodes"] for a in e["anchors"]
                if a["state"] in KNOWN and (e["id"], a["frame"]) not in matched
                for arm in ("semantic_current", "semantic_history")
            ]
        for entry in requests:
            name, frame, src = entry["episode"], entry["frame"], entry["video"]
            frames = manifest["inputs"][src]
            images = []
            for old in [*entry["history_frames"], frame]:
                item = frames[str(old)]
                path = HERE / item["file"]
                assert sha(path) == item["sha256"]
                with Image.open(path) as img:
                    images.append(resized(img.convert("RGB"), 512, entry["auto_food_box"] if frame == old else None))
            msg = [{"role": "user", "content": [
                *({"type": "image", "image": i} for i in images), {"type": "text", "text": PROMPT}]}]
            start = perf_counter()
            inputs = processor.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                   return_tensors="pt").to(model.device)
            with torch.inference_mode():
                logits = model(**inputs, logits_to_keep=1).logits[0, -1].float()
                scores = {letter: float(torch.logsumexp(logits[values], dim=0)) for letter, values in tokens.items()}
            answer = OPTIONS[max(scores, key=scores.get)]
            output["rows"].append({"camera": camera, "episode": name, "frame": frame,
                                   "arm": entry["arm"], "truth": refs[name, frame], "choice": answer,
                                   "raw_scores": scores, "elapsed_s": round(perf_counter() - start, 3)})
            write(out, output)
    output["stage"] = "complete"
    output["known_summary"] = {}
    for arm in ("semantic_current", "semantic_history"):
        known = [r for r in output["rows"] if r["arm"] == arm and r["truth"] in KNOWN]
        output["known_summary"][arm] = {"n": len(known), "correct": sum(r["truth"] == r["choice"] for r in known),
             "confusions": [{"truth": k[0], "choice": k[1], "n": n}
                            for k, n in sorted(Counter((r["truth"],r["choice"]) for r in known).items())]}
    write(out, output)
    print(output["known_summary"])


if __name__ == "__main__":
    main()
