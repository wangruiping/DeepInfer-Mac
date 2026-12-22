import json, statistics as stats, sys
from pathlib import Path

path = Path(sys.argv[1])
data = [json.loads(s) for s in path.read_text().splitlines()]
want = ["default", "block", "m4_max"]
if len(data) != 45:
    raise SystemExit(f"waiting {len(data)} of 45")
out = []
for name in dict.fromkeys(j["capture"] for j in data):
    subset = [j for j in data if j["capture"] == name]
    assert len(subset) == 9 and all(
        j["exact_capture"] and j["exact_dense"] for j in subset
    )
    rows = {}
    for arm in want:
        records = [j for j in subset if j["mode"] == arm]
        assert len(records) == 3
        trials = [t for j in records for t in j["trials"]]
        assert len(trials) == 30 and all(
            t["truth_mismatches"] == t["dense_mismatches"] == 0 for t in trials
        )
        rows[arm] = [t["ms"] for t in trials]
    meds = {k: stats.median(v) for k, v in rows.items()}
    mem = [
        max(t["peak_mlx_bytes"] for j in subset if j["mode"] == a for t in j["trials"])
        / (1 << 20)
        for a in want
    ]
    wins = [sum(x < y for x, y in zip(rows["m4_max"], rows[base])) for base in want[:2]]
    delta = [100 * (meds["m4_max"] / meds[b] - 1) for b in want[:2]]
    actual = [
        j["trials"][0]["profile"].get("dense_mode")
        for j in subset
        if j["mode"] == "m4_max"
    ]
    case = dict(
        file=name,
        rows=subset[0]["queries"],
        keys=subset[0]["keys"],
        median_ms=meds,
        wins=wins,
        delta=delta,
        max_mib=dict(zip(want, mem)),
        routed=actual,
        runs_ms=rows,
    )
    out.append(case)
    print(
        name,
        " ".join(f"{m:.2f}" for m in meds.values()),
        "wins",
        wins,
        "delta",
        [round(x, 1) for x in delta],
        "peak",
        [round(x, 1) for x in mem],
        actual[0],
    )
    if "m4_max_dense32" in (actual[0] or []):
        print(
            "  3 runs vs block",
            [
                round(
                    100
                    * (
                        stats.median(rows["m4_max"][i : i + 10])
                        / stats.median(rows["block"][i : i + 10])
                        - 1
                    ),
                    1,
                )
                for i in range(0, 30, 10)
            ],
        )
Path("summary.json").write_text(json.dumps(out, indent=2))
