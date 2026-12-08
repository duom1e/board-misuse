"""Parity run for the smaller frozen checkpoint on the same images and prompt."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "occlusion_exit_20261206"
ROOT = HERE.parents[2]
PROMPT_FILE = PREV / "qwen_exit_inference.py"

spec = importlib.util.spec_from_file_location("prior_inference", PROMPT_FILE)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def infer(model, processor, image, prompt, limit):
    image.thumbnail((512, 512))
    content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
    torch.cuda.synchronize()
    start = perf_counter()
    args = processor.apply_chat_template([{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        ids = model.generate(**args, max_new_tokens=limit, do_sample=False)
    answer_ids = ids[:, args.input_ids.shape[1]:]
    answer = processor.batch_decode(answer_ids, skip_special_tokens=True)[0]
    torch.cuda.synchronize()
    return answer, perf_counter() - start, answer_ids.shape[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("2B","4B"), default="2B")
    parser.add_argument("--mode", choices=("full", "compact", "both"), default="both")
    args = parser.parse_args()
    frozen = HERE / "compact_protocol.json"
    plan = read(frozen)
    model_dir = ROOT / "work/models" / f"Qwen3-VL-{args.size}-Instruct"
    key = HERE / f"qwen_{args.size.lower()}_comparison.json"
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.bfloat16,
                    device_map="cuda:0", attn_implementation="sdpa", local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    cases = {}
    for manifest_name in plan["manifests"]:
        m = read(PREV / manifest_name)
        cases.update({k: {r["frame"]: r for r in v["keyframes"]} for k,v in m["sets"].items()})
    outcome = dict(stage="in_progress", GPU=torch.cuda.get_device_name(0), torch=torch.__version__,
        transformers=transformers.__version__, model=f"Qwen3-VL-{args.size}-Instruct",
        config_sha256=sha(model_dir/"config.json"), files=[{"name":p.name,"bytes":p.stat().st_size}
        for p in sorted(model_dir.glob("*.safetensors"))], protocol_sha256=sha(frozen), prompt_sha256=sha(PROMPT_FILE),
        manifest_sha256={v:sha(PREV/v) for v in plan["manifests"]}, rows=[])
    save(key,outcome)
    for case, frames in plan["cases"].items():
        for f in frames:
            item = cases[case][f]
            src = PREV/item["image"]
            assert sha(src)==item["image_sha256"]
            for mode, options in plan["modes"].items():
                if args.mode != "both" and mode != args.mode:
                    continue
                with Image.open(src) as image:
                    source_size = image.size
                    rgb = image.convert("RGB")
                prompt = prior.PROMPT if mode=="full" else options["prompt"]
                answer, elapsed, tokens = infer(model,processor,rgb,prompt,options["max_new_tokens"])
                row = dict(case=case,frame=f,mode=mode,elapsed_s=round(elapsed,4),generated_tokens=tokens,answer=answer)
                try:
                    if mode=="full":
                        row["boards"] = prior.parse(answer,source_size)["boards"]
                    else:
                        clean=answer.strip().removeprefix(chr(96)*3+"json").removeprefix(chr(96)*3).removesuffix(chr(96)*3).strip()
                        obj=json.loads(clean)
                        if not isinstance(obj,dict) or set(obj)!={"boards"}:
                            raise ValueError("expected boards only")
                        row["boards"]=prior.parse(json.dumps({**obj,"containers":[],"food":[]}),source_size)["boards"]
                except (ValueError,TypeError) as err:
                    row["parse_error"]=str(err)
                outcome["rows"].append(row)
                save(key,outcome)
                print(case,f,mode,row.get("boards"),row.get("parse_error"),row["elapsed_s"],flush=True)
    outcome["stage"]="complete"
    save(key,outcome)


if __name__=="__main__":
    main()
