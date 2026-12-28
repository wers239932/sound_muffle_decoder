"""Offline integrity check for the published, source-only NoiseReduce snapshot.

Does not load models, install dependencies, inspect personal audio, or contact a server.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def main() -> None:
    ev = ROOT / "evidence"
    provenance = json.loads((ev / "provenance.json").read_bytes())
    groups = ("files_matching_pre_lock", "additional_study_files_sha256")
    count = 0
    for table in groups:
        for name, expected in provenance[table].items():
            require(Path(name).name == name, "Invalid study filename")
            require(digest(ROOT / "studies" / name) == expected, f"Study digest differs: {name}")
            count += 1

    cal_file = ev / "development_CAL.json"
    parity_file = ev / "standalone_front_parity.json"
    require(digest(cal_file) == provenance["development_calibration_sha256"], "B80 CAL digest differs")
    require(digest(parity_file) == provenance["standalone_front_parity_sha256"], "B80 parity digest differs")
    cal = json.loads(cal_file.read_bytes())
    ref = provenance["private_weights"]
    require(cal["model_sha"] == ref["sha256"] and not ref["distributed"], "Wrong historic forest record")
    require(cal["standalone_parity_sha"] == digest(parity_file), "Wrong parity reference")

    report = json.loads((ev / "aggregate_metrics.json").read_bytes())
    b80 = report["B80_source_held_out_lockbox"]
    n = b80["unique_scenes"]
    require(n == provenance["expected_scenes"], "B80 scene count differs")
    for name, row in b80["conditions"].items():
        require(row["n"] == n and row["unique_base_scenes"] == n, f"Unexpected sample count: {name}")

    mod = ROOT / "portable_whole_nr"
    require((mod / "inverse_nr.py").is_file(), "Missing standalone inference")
    public_cal = json.loads((mod / "calibration.json").read_bytes())
    numeric = provenance["portable_private_weights"]
    require(numeric["sha256"] == public_cal["numeric_model_sha"] and not numeric["distributed"], "Wrong numeric forest record")
    for key, directory in (("portable_source_sha256", mod), ("public_evidence_sha256", ev)):
        for name, expected in provenance[key].items():
            require(Path(name).name == name, "Invalid package filename")
            require(digest(directory / name) == expected, f"Published file digest differs: {name}")
    for key in ("lambda_global", "lambda_bins", "confidence_terciles"):
        require(public_cal[key] == cal[key], f"Portable calibration differs: {key}")
    for path in [ROOT / "verify_snapshot.py", *(ROOT / "studies").glob("*.py"), *mod.glob("*.py")]:
        compile(path.read_bytes(), path.name, "exec", dont_inherit=True)
    neural = ROOT / "metricgan"
    release = json.loads((neural / "snapshot_sha256.json").read_bytes())
    require(not any(release[k] for k in ("v2_numerical_state_included", "learned_checkpoints_included", "any_raw_audio_or_donor_ids_included")), "Unexpected release content declaration")
    for name, expected in release["public_files_sha256"].items():
        require(Path(name).name == name, "Invalid neural release filename")
        require(digest(neural / name) == expected, f"Neural snapshot digest differs: {name}")
        if name.endswith(".py"):
            compile((neural / name).read_bytes(), name, "exec", dont_inherit=True)
    print("OK: MetricGAN/NSNet2 source-only snapshot verified.")
    routed = ROOT / "metricgan_router"
    manifest = json.loads((routed / "snapshot_sha256.json").read_bytes())
    require(not any(manifest[k] for k in ("shipped_learned_parameters", "shipped_audio", "shipped_source_ids")), "Unexpected router release content")
    for name, expected in manifest["files"].items():
        require(Path(name).name == name, "Invalid router snapshot filename")
        require(digest(routed / name) == expected, f"Router snapshot digest differs: {name}")
        if name.endswith(".py"):
            compile((routed / name).read_bytes(), name, "exec", dont_inherit=True)
    print("OK: independent source-only MetricGAN router snapshot verified.")
    expanded = ROOT / "metricgan_b94"
    b94_manifest = json.loads((expanded / "snapshot_sha256.json").read_bytes())
    for name, entry in b94_manifest.items():
        require(Path(name).name == name, "Invalid MetricGAN B94 snapshot filename")
        file = expanded / name
        require(file.stat().st_size == entry["size"] and digest(file) == entry["sha256"], f"MetricGAN B94 snapshot differs: {name}")
        if name.endswith(".py"):
            compile(file.read_bytes(), name, "exec", dont_inherit=True)
    print("OK: source-only MetricGAN B94 expanded-data/iteration snapshot verified.")
    moderate = ROOT / "metricgan_b99"
    b99_manifest = json.loads((moderate / "snapshot_sha256.json").read_bytes())
    for name, entry in b99_manifest.items():
        require(Path(name).name == name, "Invalid MetricGAN B99 snapshot filename")
        file = moderate / name
        require(file.stat().st_size == entry["size"] and digest(file) == entry["sha256"], f"MetricGAN B99 snapshot differs: {name}")
        if name.endswith(".py"):
            compile(file.read_bytes(), name, "exec", dont_inherit=True)
    print("OK: source-only MetricGAN B99 moderate-background snapshot verified.")
    jacobian = ROOT / "metricgan_b100"
    b100_manifest = json.loads((jacobian / "snapshot_sha256.json").read_bytes())
    for name, entry in b100_manifest.items():
        require(Path(name).name == name, "Invalid MetricGAN B100 snapshot filename")
        file = jacobian / name
        require(file.stat().st_size == entry["size"] and digest(file) == entry["sha256"], f"MetricGAN B100 snapshot differs: {name}")
        if name.endswith(".py"):
            compile(file.read_bytes(), name, "exec", dont_inherit=True)
    print("OK: source-only B100 bounded derivative snapshot verified.")
    for label in ("metricgan_b101", "metricgan_b102", "metricgan_b104", "metricgan_b105", "metricgan_b106", "metricgan_b107"):
        snapshot = ROOT / label
        manifest = json.loads((snapshot / "snapshot_sha256.json").read_bytes())
        for name, entry in manifest.items():
            require(Path(name).name == name, "Invalid MetricGAN snapshot filename")
            file = snapshot / name
            require(file.stat().st_size == entry["size"] and digest(file) == entry["sha256"], f"{label} snapshot differs: {name}")
            if name.endswith(".py"):
                compile(file.read_bytes(), name, "exec", dont_inherit=True)
        print(f"OK: source-only {label} snapshot verified.")
    print(f"OK: {count} historical files; B80 CAL and parity match; {n} source-held-out scenes. No weights or data required.")


if __name__ == "__main__":
    main()
