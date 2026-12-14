"""Check the schedule and replay invariants without loading model weights."""
from collections import Counter
from recheck import ARMS, HERE, INFERENCE, KNOWN, MANIFEST, SCORES, active_query, jobs, read, select_grid, sha


def verify_causality():
    frames = [{"frame":i,"activity":{"reliable":True,"possible_cut":False,"score":value}}
              for i,value in enumerate([0,.01,.8,.6,.9,.1,0,0])]
    sample = select_grid(frames,2,.5)
    assert sample["periodic"] == [{"frame":2,"reason":"midpoint"},{"frame":6,"reason":"midpoint"}]
    assert sample["triggered"] == [{"frame":2,"reason":"motion"},{"frame":4,"reason":"motion"}]
    frames[2]["activity"]["possible_cut"] = True
    assert select_grid(frames,2,.5)["triggered"][0]["frame"] == 3
    frames[3]["activity"]["reliable"] = False
    assert select_grid(frames,2,.5)["triggered"][0] == {"frame":3,"reason":"deadline"}
    window = {"video":"test","fps":20.,"start":0,"schedules":{"periodic":[{"frame":5},{"frame":10}]}}
    mock = {("test",5):{"seconds":.5,"boxes":{"food":[[0,0,3,3]]}},("test",10):{"seconds":1.5,"boxes":None}}
    offline = jobs(window,"periodic",mock,"offline")
    assert active_query(offline,4,20.,[],.75)[1] == "no_answer_yet"
    assert active_query(offline,9,20.,[8],.75)[1] == "cut_reset"
    assert active_query(offline,10,20.,[10],.75)[1] == "parse_failure"
    assert active_query(offline,26,20.,[],.75)[1] == "expired"
    serial = jobs(window,"periodic",mock,"serial")
    assert [j["completed"] for j in serial]==[.75,2.25]
    assert active_query(serial,10,20.,[],.75)[1] == "no_answer_yet"


def verify_results():
    m, inf, scores = read(MANIFEST),read(INFERENCE),read(SCORES)
    assert sha(HERE/"activity.py")==m["activity_sha256"]
    assert scores["manifest_sha256"]==inf["manifest_sha256"]==sha(MANIFEST)
    assert scores["inference_sha256"]==sha(INFERENCE) and inf["stage"]=="complete"
    assert all(sha(HERE/q["image"])==q["jpeg_sha256"] for q in m["queries"])
    for w in m["windows"]:
        for arm in ARMS:
            rows = w["schedules"][arm]
            assert len(rows)==w["queries"]==len(w["schedules"]["bounds"])
            assert all(lo<=row["frame"]<=hi for row,(lo,hi) in zip(rows,w["schedules"]["bounds"],strict=True))
    counts=Counter((a["mode"],a["arm"]) for a in scores["per_anchor"] if a["state"] in KNOWN)
    assert len(set(counts.values()))==1
    for row in scores["per_anchor"]:
        if row["query_frame"] is not None:
            assert row["query_frame"]<=row["frame"]
    print("Verified schedule, per-frame causality, exact model input hashes and report counts.")


if __name__=="__main__":
    verify_causality()
    if SCORES.is_file():
        verify_results()
