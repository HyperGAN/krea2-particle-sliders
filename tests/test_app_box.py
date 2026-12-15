"""Read-only consistency checks for the fixed Sliders fit and attached sampling case."""
import hashlib
import json
import math
from pathlib import Path


def canonical(value):
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def test_private_worker_profile():
    docs = Path(__file__).resolve().parents[1] / "docs"
    data = json.loads((docs / "modal-boxes.json").read_text())
    example = json.loads((docs / "modal-panel.json").read_text())
    assert data["schema"] == "particle-slider-modal-boxes-v1"
    model = example["model"]
    assert model == "krea-2"
    record = data["profiles"][model]
    assert canonical(record) == "f45462f528ecfc62338c878d8364fbcdca67cee57c11de3aa0ed3f32a1710ab9"
    assert canonical(example) == "6f08871f63708356aad724136df90a36705ef7ef7956b3a78f04de0594738bdd"
    m, w, b = record["measurement"], record["workload"], record["box"]
    assert w["model_revision"] == "ec7aa643a4da7e56a08c1778e03e837a2e57a94b"
    assert w["panel_sha256"] == canonical(example["panel"])
    assert m["schema"] == "particle-slider-paired-measurement-v1"
    assert m["profile_sha256"] == "8658fca5093dcb5f6bc464a346665fb46c610c0cbae54487fd6e0bc1ef3c22aa"
    assert canonical(dict(model=model, box=b, workload=w)) == m["profile_sha256"]
    assert b["memory"] > 0 and b["cpu"] > 0 and b["gpu"]
    assert math.isclose(
        m["app_setup_seconds"] + m["first_update_seconds"], m["launcher_to_first_seconds"], abs_tol=.003
    )
    phases = m["phases"]
    assert set(phases) == {"setup", "training", "control", "attached"}
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in phases.values())
    assert 0 < m["backprop_seconds"] <= phases["training"]["seconds"]
    assert sum(p["seconds"] for p in phases.values()) <= m["worker_seconds"] + .002
    replay = sum(phases[k]["seconds"] for k in ("control", "attached"))
    evidence = record["evidence"]
    assert abs(evidence["replay_s"] - replay) < .001
    charge = (m["backprop_seconds"] + replay) * m["worker_hour_usd"] / 3600
    assert abs(charge - evidence["fit_replay_worker_usd"]) < .000001
    assert 0 < charge <= m["app_usd"]
    sample = w["sampling"]
    checks = example["checks"]
    pairs = checks["pairs"]
    assert sample["adapter"] == "particle" and sample["strength"] != 0
    assert len(pairs) == sample["unloaded_controls"] == sample["pairs"]
    assert len({p["prompt"] for p in pairs}) == len(pairs)
    assert [[p["prompt"], p["seed"]] for p in pairs] == example["panel"]["held"]
    assert all(p["unloaded_sha256"] == p["zero_sha256"] != p["active_sha256"] for p in pairs)
    assert sum(p["drop_pct"] > 0 for p in pairs) == evidence["positive"]
    assert abs(sum(p["drop_pct"] for p in pairs) / len(pairs) - evidence["mean_drop_pct"]) < .0001
    assert sum(p["image_cosine"] for p in pairs) / len(pairs) >= .90
    for subject in ("control_subject", "active_subject"):
        assert sum(p[subject] for p in pairs) / len(pairs) >= .28
    assert evidence["screen"] == "image_pass" and evidence["mean_drop_pct"] >= 5
    assert evidence["positive"] >= math.ceil(.75 * len(pairs))


def test_alternatives_preserve_the_held_out_workload():
    docs = Path(__file__).resolve().parents[1] / "docs"
    other = json.loads((docs / "modal-comparisons.json").read_text())
    model = other["model"]
    ref = json.loads((docs / "modal-boxes.json").read_text())["profiles"][model]

    def comparable(record):
        return {k: v for k, v in record["workload"].items() if k != "allocator_limit_mib"}

    assert len(other["trials"]) >= 2
    for row in other["trials"]:
        assert comparable(row) == comparable(ref)
        measured = row["measurement"]
        assert measured["profile_sha256"] == canonical(dict(model=model, box=row["box"], workload=row["workload"]))
        proof = row["evidence"]
        assert proof["screen"] == "image_pass" and proof["positive"] == proof["pairs"]
        assert proof["attached_samples"] == proof["pairs"] == proof["neutral_checks"]
        playback = sum(measured["phases"][arm]["seconds"] for arm in ("control", "attached"))
        price = (measured["backprop_seconds"] + playback) * measured["worker_hour_usd"] / 3600
        assert abs(price - proof["fit_replay_worker_usd"]) < 1e-6
        assert 0 < price <= measured["app_usd"]
