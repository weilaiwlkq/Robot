"""Validate all paired episodes and rebuild tables. No MuJoCo, weights or network."""
import csv
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
TASKS = [f"speed{s}_{space}" for s in (2, 5, 8) for space in ("original", "narrow")]


def read(path):
    with (DATA / path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def body(task):
    path = DATA / "bodies" / f"{task}.xml"
    doc = ET.parse(path)
    branches = doc.findall("./worldbody/body/body")
    counts = [len(list(b.iter("body"))) for b in branches]
    seg = doc.findall(".//worldbody//geom[@type='capsule']")
    lengths = [np.linalg.norm(np.diff(np.fromstring(g.get("fromto"), sep=" ").reshape(2, 3), axis=0)) for g in seg]
    hinges = doc.findall(".//worldbody//joint[@type='hinge']")
    assert len(seg) == len(hinges) == sum(counts)
    return dict(task=task, nodes=1 + len(seg), hinges=len(hinges), branches="/".join(map(str, counts)),
                length=np.mean(lengths), radius=np.mean([float(g.get("size")) for g in seg]),
                gear=np.mean([float(m.get("gear")) for m in doc.findall("./actuator/motor")]),
                sha256=sha256(path.read_bytes()).hexdigest())


def ci(a):
    # Resample entire reset episodes. A paired contrast is differenced before resampling.
    rng = np.random.default_rng(416)
    m = a[rng.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
    return np.quantile(m, [.025, .975])


def group_stats(task, condition, rows):
    x = lambda k: column(rows, k)
    n = len(rows)
    assert [int(r["seed"]) for r in rows] == list(range(20000, 20000 + n))
    lo, hi = ci(x("mae"))
    values = dict(task=task, condition=condition, n=n)
    for key in ("speed", "mae", "rel_mae", "ret", "steps", "in20_fixed", "extra_kg"):
        values[key] = x(key).mean()
    values.update(mae_sd=x("mae").std(ddof=1), mae_lo=lo, mae_hi=hi,
                  p90_episode_mae=np.quantile(x("mae"), .90), full=int(x("full").sum()))
    for threshold in (5, 10, 15):
        values[f"pass{threshold}"] = int(((x("full") == 1) & (x("rel_mae") <= threshold / 100)).sum())
    for reason in ("tilt", "height", "other"):
        values[reason] = sum(r["reason"] == reason for r in rows)
    assert sum(values[k] for k in ("tilt", "height", "other", "full")) == n
    return values


def main():
    OUT.mkdir(exist_ok=True)
    budget = {r["task"]: r for r in read("budget.csv")}
    training = read("training.csv")
    paired, initial, fixed = [read(f"{s}.csv") for s in ("payload", "initial", "fixed_kg")]
    assert (len(paired), len(initial), len(fixed)) == (480, 120, 120)
    init = body("initial")
    designs, stats, effects, drift, motion = [init], [], [], [], []
    for task in TASKS:
        target = float(task[5])
        trained = [r for r in training if r["task"] == task]
        assert len(trained) == int(budget[task]["epochs"])
        assert int(trained[-1]["train_steps"]) == int(budget[task]["steps"]) >= 60000000
        assert np.all(np.diff(column(trained, "train_steps")) > 0)
        assert np.all(column(trained, "epoch") == np.arange(1, len(trained) + 1))
        d = body(task)
        assert d["sha256"] == budget[task]["body_sha256"]
        original = read(f"episodes/{task}.csv")
        assert len(original) == 50
        for r in original:
            assert r["full_horizon"] == "True" and int(r["execution_steps"]) == 1000
            assert int(r["body_nodes"]) == d["nodes"] and int(r["hinges"]) == d["hinges"]
            r.update(full=1, reason="complete", speed=r["mean_speed"], mae=r["speed_mae"],
                     rel_mae=r["relative_mae"], ret=r["return_value"], steps=1000,
                     in20_fixed=r["within_20pct"], extra_kg=0)
        stats.append(group_stats(task, "official", original))
        groups = {str(p): [r for r in paired if r["task"] == task and r["load_pct"] == str(p)]
                  for p in (0, 25, 50, 100)}
        groups["1kg"] = [r for r in fixed if r["task"] == task]
        groups["initial"] = [r for r in initial if r["task"] == task]
        zero = groups["0"]
        d["mass_kg"] = float(zero[0]["mass_kg"])
        init["mass_kg"] = float(groups["initial"][0]["mass_kg"])
        designs.append(d)
        for key, rows in groups.items():
            assert len(rows) == 20 and len(set(r["reset_hash"] for r in rows)) == 20
            for i, r in enumerate(rows):
                is_initial = key == "initial"
                assert r["design_hash"] == (init if is_initial else d)["sha256"]
                assert r["model_hash"] == zero[0]["model_hash"]
                assert float(r["target"]) == target and 0 < int(r["steps"]) <= 1000
                assert float(r["in20_fixed"]) <= int(r["steps"]) / 1000
                assert int(r["success"]) == int(int(r["full"]) and float(r["rel_mae"]) <= .10)
                assert np.isclose(float(r["mae"]), target * float(r["rel_mae"]))
                if not is_initial:
                    assert r["reset_hash"] == zero[i]["reset_hash"]
                    assert np.isclose(d["mass_kg"], float(r["mass_kg"]))
                    expected = 1.0 if key == "1kg" else d["mass_kg"] * int(key) / 100
                    assert np.isclose(float(r["extra_kg"]), expected)
            stats.append(group_stats(task, key, rows))
            if key not in ("initial", "0"):
                for field in ("mae", "speed", "ret", "in20_fixed", "full"):
                    delta = column(rows, field) - column(zero, field)
                    lo, hi = ci(delta)
                    effects.append(dict(task=task, condition=key, metric=field, mean_delta=delta.mean(),
                                        low95=lo, high95=hi, n=20))
            if key != "1kg":
                name = task + ("_initial_0" if key == "initial" else "_" + key)
                trace = read(f"traces/{name}_20000.trace.csv")
                v = column(trace, "vx")
                assert len(trace) == int(rows[0]["steps"])
                assert np.isclose(v.mean(), float(rows[0]["speed"]), atol=1e-10, rtol=0)
                assert np.isclose(column(trace, "reward").sum(), float(rows[0]["ret"]))
                m = dict(case=name, steps=len(v), mean_speed=v.mean(), peak_tilt=column(trace, "tilt_deg").max())
                if len(v) > 50:
                    m.update(after2s_mean=v[50:].mean(), after2s_sd=v[50:].std(),
                             after2s_median_tilt=np.median(column(trace, "tilt_deg")[50:]))
                motion.append(m)
        diff = column(zero, "mae") - column(original[:20], "mae")
        np.testing.assert_allclose(diff, column(zero, "delta_reference"), atol=1e-12)
        drift.append(dict(task=task, mean_abs_mae_diff=np.abs(diff).mean(), max_abs_mae_diff=np.abs(diff).max(),
                          max_abs_speed_diff=np.max(np.abs(column(zero,"speed")-column(original[:20],"speed")))))
    assert len(training) == sum(int(v["epochs"]) for v in budget.values())
    for f, items in [("summary", stats), ("body", designs), ("paired", effects),
                     ("motion", motion), ("replay_drift", drift)]:
        write(f + ".csv", items)
    print(f"Validated {len(training)} epochs, 300 official episodes, 480 matched load episodes,"
          " 120 fixed-mass episodes and 120 initial-body controls.")


if __name__ == "__main__":
    main()
