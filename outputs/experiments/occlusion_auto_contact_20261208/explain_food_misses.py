"""Small-sample breakdown of observable failure modes and ROI-match sensitivity."""
from collections import Counter, defaultdict
from run_food_detectors import OUT, PRIOR, read, sha, write


def main():
    replay=OUT/"automatic_contact_replay.json"
    predictions=OUT/"automatic_food_predictions.json"
    prior=PRIOR/"contact/source_contact_truth.json"
    qwen=PRIOR/"contact_qwen_predictions.json"
    doc=read(replay)
    by_video=defaultdict(list)
    presets=("foodseg:960:0.25:strict_iou","foodseg:960:0.05:strict_iou",
             "qwen_food:512:None:strict_iou","qwen_food:512:None:grouped_roi")
    tables={}
    for key in presets:
        bucket={}
        for group in ("direct","container_over_board","container_beside_board","container_board_out_of_view","unknown"):
            selected=[row for row in doc["methods"][key]["targets"] if row["relation"]==group]
            bucket[group]=[{
                "id":r["label_id"],"any_automatic_cand":r["count_predicted_food"]>0,
                "is_matched":r["prediction"] is not None,"final_state":r["arms"]["auto_board_container"]["outcome"],
                "manual_board_only_outcome":r["arms"]["manual_board_only"]["outcome"],
                "manual_board_qwen_container_outcome":r["arms"]["manual_board_container"]["outcome"],
            } for r in selected]
        tables[key]=bucket
    reference_coverage={}
    fixed=result_bins(tables)
    for key in presets:
        by_video.clear()
        for subset in tables[key].values():
            for row in subset:
                by_video[row["id"].split("-f")[0]].append(row)
        reference_coverage[key]={src:{"n":len(items),"matched":sum(i["is_matched"] for i in items),
            "relation_outcomes":dict(Counter(i["final_state"] for i in items))} for src,items in by_video.items()}
    write(OUT/"miss_decomposition.json",{"inputs_sha256":{p.name:sha(p) for p in (replay,predictions,prior,qwen)},
       "note":"Detection matched but uncertain is separate from no correctly matched food. If labels not exhaustive, count of unrelated boxes is only a diagnostic. Grouped ROI alternative assessed in main replay.",
       "failure_stages_by_relation":fixed,"by_video":reference_coverage,"detail":tables})
    for a,b in fixed.items():
        print(a,b)


def result_bins(tables):
    results={}
    for key,rows in tables.items():
        samples={}
        for group,items in rows.items():
            samples[group]=dict(Counter(
                "no_food_candidates" if not r["any_automatic_cand"] else
                "candidates_but_no_roi_match" if not r["is_matched"] else r["final_state"]
                for r in items))
        results[key]=samples
    return results


if __name__=="__main__": main()
