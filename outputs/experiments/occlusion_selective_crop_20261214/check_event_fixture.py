"""Deterministic controlled-use regression using manual contact observations."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
EXPERIMENTS=HERE.parent
CONTACT=EXPERIMENTS/"occlusion_localize_20261208/contact/source_contact_truth.json"
TRANSITION=EXPERIMENTS/"occlusion_transition_20261209/prelabel_fixed/transition_truth.json"
OUTPUT=HERE/"controlled_event_regression.json"


def open_rule():
    candidate=ROOT/"outputs/misuse_rules.py"
    path=candidate if candidate.is_file() else ROOT/"misuse_rules.py"
    spec=importlib.util.spec_from_file_location("controlled_legacy_misuse",path)
    import sys
    rule=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=rule
    spec.loader.exec_module(rule)
    return rule


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verdict(allowed,category,contact):
    if not allowed or category is None or contact=="unknown":
        return "needs_review"
    if contact in {"held","container"}:
        return "no_misuse_in_interval"
    if contact!="direct":
        raise ValueError(f"Unknown contact {contact}")
    return "misuse" if category not in allowed else "no_misuse_in_interval"


def fixtures():
    contact=read(CONTACT)["labels"]
    pork=[]
    for label in contact:
        if label["source_id"]!="BV1UALG6XEPE":
            continue
        frame,relation=label["source_frame"],label["relation"]
        if frame in (3720,3960) and relation in {"direct","container_over_board","container_beside_board"}:
            pork.append((label,"direct" if relation=="direct" else "container",
                         "misuse" if relation=="direct" else "no_misuse_in_interval"))
        if frame in (3840,4080) and relation=="unknown":
            pork.append((label,"unknown","needs_review"))
    assert len(pork)==6
    rows=[{"id":r["label_id"],"source":r["source_id"],"frame":r["source_frame"],
           "allowed":["vegetable"],"food":"meat","contact":k,"expected":expected,
           "food_box":r["target_food_roi_xyxy"],"board_box":r["visible_board_roi_xyxy"]}
          for r,k,expected in pork]
    chili=next(r for r in read(TRANSITION)["episodes"] if r["source_id"]=="BV1j441157px")
    for anchor in chili["anchors"]:
        mode=anchor["state"]
        rows.append({"id":f"chili_{anchor['frame']}","source":chili["source_id"],"frame":anchor["frame"],
                    "allowed":["meat"],"food":"vegetable","contact":"direct" if mode=="board" else mode,
                    "expected":"misuse" if mode=="board" else "needs_review" if mode=="unknown" else "no_misuse_in_interval",
                    "food_box":anchor["food_box"],"board_box":None})
    for r in contact:
        if r["source_id"]=="BV1hK411u73L" and r["source_frame"] in (10176,10380,10464) and r["relation"]!="no_target":
            assert r["relation"].startswith("container")
            rows.append({"id":r["label_id"],"source":r["source_id"],"frame":r["source_frame"],
                        "allowed":["vegetable"],"food":"meat","contact":"container","expected":"no_misuse_in_interval",
                        "food_box":r["target_food_roi_xyxy"],"board_box":r["visible_board_roi_xyxy"]})
    assert len(rows)==14
    rows.extend([
        {"id":"missing_board_usage","source":"synthetic_logic_only","allowed":[],"food":"meat","contact":"direct","expected":"needs_review"},
        {"id":"missing_food_category","source":"synthetic_logic_only","allowed":["vegetable"],"food":None,"contact":"direct","expected":"needs_review"},
        {"id":"permitted_contact","source":"synthetic_logic_only","allowed":["vegetable"],"food":"vegetable","contact":"direct","expected":"no_misuse_in_interval"},
    ])
    return rows


def main():
    legacy=open_rule()
    rows=fixtures()
    for case in rows:
        given=case["allowed"],case["food"],case["contact"]
        case["observed"]=verdict(*given)
        assert case["observed"]==case["expected"],case["id"]
        board=case.get("board_box")
        food=case.get("food_box")
        if board and food:
            rule=legacy.BoardRule("controlled_board",tuple(board),frozenset(case["allowed"]))
            prediction=legacy.Detection(case["food"],1.,tuple(food))
            case["rectangle_only_status"]=legacy.evaluate([rule],[prediction])[0]["status"]
    result={"scope":"Logic regression with injected hypothetical board use and annotated contact. These are neither independent site labels nor model accuracy. Geometry-only engine results are diagnostic.",
             "verified":len(rows),"categories":dict(Counter(r["observed"] for r in rows)),"cases":rows}
    OUTPUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(result["verified"],result["categories"])
    print("Rectangle-only potential conflict on container examples:",
          sum(r.get("rectangle_only_status")=="suspected_misuse" and r["contact"]=="container" for r in rows))


if __name__=="__main__":
    main()
