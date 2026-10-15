import json, sys, math
sys.path.insert(0, ".")
from hpo import study as S
st = json.load(open(sys.argv[1] + "/state.json"))
T = st["trials"]
asha = [t for t in T if t["kind"] == "asha"]
fixed = [t for t in T if t["kind"] != "asha"]
from collections import Counter
print("Status:", Counter(t["status"] for t in T))
for k in range(4):
    print(f"rung {k}: {sum(str(k) in t['rungs'] for t in asha)} done")
print("fixed:", [(t["id"], t["status"], t["ckpt"], sorted(t["rungs"])) for t in fixed])
bad = 0
for t in T:
    pts = sorted(int(u) for u in t["history"])
    exp = list(range(0, t["ckpt"] + 1, S.EVAL_EVERY))
    if t["status"] != "queued" and [p for p in pts if p <= t["ckpt"]] != exp:
        bad += 1; print("history gap", t["id"], pts[:5], t["ckpt"])
    for k, v in t["rungs"].items():
        h = t["history"].get(str(S.RUNGS[int(k)]))
        obj = h[2] if h is not None and len(h) > 2 and h[2] is not None else (h[1] if h else None)
        if h is None or not (obj == v or (math.isinf(v) and not math.isfinite(obj))):
            bad += 1; print("rung mismatch", t["id"], k, v, h)
    if t["status"] in ("idle", "finished") and t["ckpt"] != t["goal"]:
        bad += 1; print("ckpt != goal", t["id"])
# ASHA promotion check vs. final ranking: the final top third of each rung must have been promoted
for k in range(3):
    done = sorted([t for t in asha if str(k) in t["rungs"]], key=lambda t: (t["rungs"][str(k)], t["id"]))
    top = done[: len(done) // 3]
    notprom = [t["id"] for t in top if str(k + 1) not in t["rungs"] and math.isfinite(t["rungs"][str(k)])]
    print(f"rung {k}: top {len(top)} of {len(done)}, not promoted: {notprom}")
segs = sum(len(t["segments"]) for t in T)
res = Counter(s["result"] for t in T for s in t["segments"])
print("segments", segs, res, "diverged", [t["id"] for t in T if t.get("diverged")])
print("BAD", bad)
