"""Audit the saved CPU utility screen without fitting or selecting on validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COSTS = (1, 4, 16, 64, 256)
SAVINGS = 0.5
SEED = 42
BASELINES = {
    "never-copy": {},
    "always-copy-eligible": {},
    "ewma": {},
    "write-aware-ewma": {},
    "poisson-ewma": {"prior_write_rate": 0.05, "prior_windows": 1},
}
GRID = {
    "prefix-mean": [{"prior": 16}, {"prior": 64}],
    "lightgbm": [{"leaves": 7}, {"leaves": 15}],
    "hist-gradient": [{"leaves": 7}, {"leaves": 15}],
    "weighted-logistic": [{"regularization_c": 0.1}, {"regularization_c": 1.0}],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def check_hash(path, expected):
    actual = digest(path)
    require(actual == expected, f"SHA-256 mismatch: {path}")
    return actual


def verify_inputs(models, dataset, settings):
    require(settings["status"] == "complete", "screen is incomplete")
    require(settings["costs"] == list(COSTS) and settings["read_savings"] == SAVINGS
            and settings["seed"] == SEED, "unexpected cost, savings, or seed configuration")
    metadata_path = dataset.with_name("metadata.json")
    metadata_hash = settings["dataset_metadata_sha256"]
    source_hash = settings["source_sha256"]
    metadata = read_json(metadata_path)
    require(metadata["data_sha256"] == settings["dataset_sha256"], "settings and metadata disagree on dataset hash")
    require(metadata["label_mode"] == "request-order", "expected request-order dataset")
    require(all(metadata[key] == settings[key] for key in ("context", "horizon")),
            "settings and metadata disagree on window dimensions")
    hashes = {
        "cases.npz": check_hash(dataset, metadata["data_sha256"]),
        "dataset_metadata": check_hash(metadata_path, metadata_hash),
        "dataset_metadata_snapshot": check_hash(models / "dataset-metadata.json", metadata_hash),
        "screen_source_snapshot": check_hash(models / "screen-source.py", source_hash),
        "screen_source_workspace": digest(ROOT / "ml/utility_screen.py"),
        "dataset_label_source_snapshot": check_hash(
            dataset.with_name("label-source.py"), metadata["label_source_sha256"]
        ),
    }
    hashes["workspace_source_matches_snapshot"] = hashes["screen_source_workspace"] == source_hash
    return metadata, hashes


def load_cases(dataset, metadata):
    cases = {}
    horizon = metadata["horizon"]
    with np.load(dataset, allow_pickle=False) as archive:
        for part in ("train", "validation"):
            rows = {key: archive[f"{part}_{key}"] for key in (
                "history", "trace", "bucket", "origin"
            )}
            future, prefix, stored_truth = (
                archive[f"{part}_{key}"] for key in ("future", "prefix_gets", "usable")
            )
            n = len(rows["trace"])
            require(rows["history"].shape == (n, 2, metadata["context"])
                    and all(rows[k].shape == (n,) for k in ("trace", "bucket", "origin"))
                    and future.shape == (n, 2, horizon) and prefix.shape == (n, horizon),
                    f"{part}: invalid array shapes")
            require(len(set(zip(rows["trace"], rows["bucket"], rows["origin"]))) == n,
                    f"{part}: duplicate candidate rows")
            mutates = future[:, 1] > 0
            reads = future[:, 0]
            require(np.isfinite(future).all() and (future >= 0).all()
                    and (prefix >= 0).all() and (prefix <= reads).all()
                    and np.array_equal(prefix[~mutates], reads[~mutates]), f"{part}: invalid prefix counts")
            synth = np.char.startswith(rows["trace"], "synthetic-")
            require(not prefix[synth][mutates[synth]].any(), f"{part}: synthetic is not writes-first")
            require((rows["origin"] >= metadata["context"]).all(), f"{part}: insufficient history")
            steps = np.arange(horizon)
            first = np.min(np.where(mutates, steps, horizon), axis=1)
            truth = np.where(steps <= first[:, None], prefix, 0).sum(axis=1, dtype=np.float64)
            np.testing.assert_array_equal(truth, stored_truth, err_msg=f"{part}: ground truth")
            public = set(rows["trace"][~synth])
            require(public <= metadata["sources"].keys(), f"{part}: unknown public source")
            require(np.char.startswith(rows["trace"][synth], f"synthetic-{part}-").all(),
                    f"{part}: unexpected synthetic series ID")
            for name, source in metadata["sources"].items():
                origin = rows["origin"][rows["trace"] == name]
                start = metadata["context"] if part == "train" else source["train_end"]
                end = source["train_end"] if part == "train" else source["validation_end"]
                require(len(origin) == source[part] and ((origin >= start) & (origin + horizon <= end)).all(),
                        f"{part}: wrong source population or label horizon for {name}")
            cases[part] = {**rows, "truth": truth, "synthetic": synth}
    require(not set(cases["train"]["trace"]) & set(cases["validation"]["trace"][cases["validation"]["synthetic"]]),
            "synthetic series reused across train and validation")
    return cases


def rebuild_split(models, train, metadata, settings):
    trace, origin, synth = (train[k] for k in ("trace", "origin", "synthetic"))
    role = np.full(len(trace), "purged")
    cuts = {}
    for name, source in metadata["sources"].items():
        end = source["train_end"]
        cut = end * 3 // 4
        take = trace == name
        role[take & (origin <= cut - metadata["horizon"])] = "fit"
        role[take & (origin >= cut)] = "tune"
        cuts[name] = {"train_end": end, "cut": cut, **{
            key: int(np.count_nonzero(take & (role == key))) for key in ("fit", "tune", "purged")
        }}
    require(cuts == settings["source_cuts"], "public split provenance differs from dataset")
    ids = sorted(set(trace[synth]))
    ids = np.random.default_rng(SEED).permutation(ids)
    cut = len(ids) * 3 // 4
    for key, series in (("fit", ids[:cut]), ("tune", ids[cut:])):
        require(sorted(series.tolist()) == settings[f"synthetic_{key}_series"],
                f"synthetic {key} series provenance differs")
        role[np.isin(trace, series)] = key
    with np.load(models / "inner-split.npz", allow_pickle=False) as saved:
        for key in ("trace", "bucket", "origin"):
            np.testing.assert_array_equal(saved[key], train[key], err_msg=f"split {key} order")
        for key in ("fit", "tune", "purged"):
            require(saved[key].dtype == np.dtype(bool), f"split {key} is not a boolean mask")
            np.testing.assert_array_equal(saved[key], role == key, err_msg=f"split {key} mask")
    return role


def expected_grid(regimes):
    require(regimes in (["public-only"], ["mixed"], ["public-only", "mixed"]), "unexpected regimes")
    return {
        f"{regime}__{family}__{i:02d}": (regime, family, i, params)
        for regime, families in [("shared", {key: [val] for key, val in BASELINES.items()}),
                                 *((regime, GRID) for regime in regimes)]
        for family, configs in families.items()
        for i, params in enumerate(configs)
    }


def read_predictions(path, cases, indices, expected):
    with np.load(path, allow_pickle=False) as archive:
        saved = {k: archive[k] for k in archive.files}
    ids = saved["model_id"].tolist()
    require(len(ids) == len(expected) and set(ids) == set(expected), f"{path.name}: missing or extra methods")
    for key in ("truth", "trace", "bucket", "origin"):
        np.testing.assert_array_equal(saved[key], cases[key][indices], err_msg=f"{path.name}: {key} alignment")
    np.testing.assert_array_equal(saved["archive_row"], indices, err_msg=f"{path.name}: row selection")
    np.testing.assert_array_equal(saved["costs"], COSTS, err_msg=f"{path.name}: cost axis")
    shape = (len(ids), len(indices), len(COSTS))
    require(saved["copy"].dtype == np.dtype(bool) and saved["copy"].shape == shape
            and saved["gate_scores"].shape == shape and saved["predicted_reads"].shape == shape[:2],
            f"{path.name}: wrong prediction shapes or copy dtype")
    for i, model in enumerate(ids):
        family = expected[model][1]
        reads, gate, copies = (saved[key][i] for key in ("predicted_reads", "gate_scores", "copy"))
        if family == "weighted-logistic":
            require(np.isnan(reads).all() and ((gate >= 0) & (gate <= 1)).all(), f"{model}: invalid gate score")
            decisions = gate > 0.5
        elif family == "always-copy-eligible":
            require(np.isnan(reads).all() and np.isnan(gate).all(), f"{model}: unexpected scores")
            decisions = np.ones_like(copies)
        else:
            require(np.isnan(gate).all() and np.isfinite(reads).all() and (reads >= 0).all(),
                    f"{model}: invalid read forecast")
            if family == "never-copy":
                require(not reads.any(), "never-copy must have zero read forecasts")
            decisions = reads[:, None] > np.array(COSTS) / SAVINGS
        np.testing.assert_array_equal(copies, decisions, err_msg=f"{path.name}: {model} gate")
    return saved


def independent_scores(saved, synthetic):
    y = saved["truth"]
    scores = {}
    for domain, take in (("public", ~synthetic), ("synthetic", synthetic)):
        if not take.any():
            continue
        truth = y[take]
        total = float(truth.sum())
        for i, model in enumerate(saved["model_id"].tolist()):
            pred = saved["predicted_reads"][i, take]
            abs_error = None if np.isnan(pred).all() else float(np.linalg.norm(pred - truth, ord=1))
            for j, cost in enumerate(COSTS):
                copy = saved["copy"][i, take, j]
                payoff = truth * SAVINGS - cost
                gain = payoff > 0
                harm, miss = (payoff < 0) & copy, gain & ~copy
                net = float(payoff[copy].sum())
                oracle = float(payoff[gain].sum())
                scores[model, domain, cost] = {
                    "cases": len(truth), "labeled_reads": total, "copies": int(copy.sum()),
                    "wape_pct": None if abs_error is None or total == 0 else 100 * abs_error / total,
                    "mae": None if abs_error is None else abs_error / len(truth),
                    "beneficial_candidates": int(gain.sum()), "harmful_copies": int(harm.sum()),
                    "missed_beneficial": int(miss.sum()),
                    "harmful_loss_read_equivalents": float((-payoff[harm]).sum()),
                    "missed_gain_read_equivalents": float(payoff[miss].sum()),
                    "net_saved_read_equivalents": net, "oracle_gain_read_equivalents": oracle,
                    "oracle_regret_read_equivalents": oracle - net,
                }
    return scores


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_scores(path, scores):
    seen = set()
    keys = ("model_id", "domain", "cost")
    for row in read_table(path):
        key = row[keys[0]], row[keys[1]], int(row[keys[2]])
        require(key in scores and key not in seen, f"{path.name}: unexpected or duplicate row {key}")
        seen.add(key)
        require(row.keys() == set(keys) | scores[key].keys(), f"{path.name}: unexpected columns")
        for field, expected in scores[key].items():
            actual = row[field]
            message = f"{path.name}: {key} {field}"
            if expected is None:
                require(actual == "", f"{message}: expected blank")
            elif isinstance(expected, int):
                require(int(actual) == expected, f"{message}: bad count")
            else:
                np.testing.assert_allclose(float(actual), expected, rtol=1e-11, atol=1e-9, err_msg=message)
    require(seen == scores.keys(), f"{path.name}: missing score rows")


def verify_selection(models, settings, grid, scores, role, synthetic):
    inner_rank = {}
    for model in grid:
        rows = [scores[model, "public", cost] for cost in COSTS]
        inner_rank[model] = float(np.mean([
            row["oracle_regret_read_equivalents"] / max(1, row["oracle_gain_read_equivalents"]) for row in rows
        ]))
    ordered = sorted(grid, key=lambda model: (inner_rank[model], model))
    overall = ordered[0]
    require(overall == settings["overall_inner_choice"], "incorrect overall choice")
    winners = {}
    for model in ordered:
        winners.setdefault(grid[model][:2], model)
    frozen = set(winners.values())
    expected = {}
    for model, (regime, family, i, params) in grid.items():
        expected[model] = {
            "model_id": model, "regime": regime, "family": family, "variant": i, "params": params,
            "public_inner_fit_cases": 0 if regime == "shared" else int(((role == "fit") & ~synthetic).sum()),
            "synthetic_inner_fit_cases": int(((role == "fit") & synthetic).sum()) if regime == "mixed" else 0,
            "public_inner_tune_mean_normalized_regret": inner_rank[model],
            "frozen_for_validation": model in frozen, "overall_inner_choice": model == overall,
        }
    require(len(settings["configs"]) == len(expected), "missing or extra settings configs")
    require({row["model_id"]: row for row in settings["configs"]} == expected,
            "settings configs differ from reconstructed inner selection")
    actual = read_table(models / "inner-selection.csv")
    require(len(actual) == len(expected), "missing or extra selection rows")
    for row in actual:
        check = expected[row["model_id"]]
        params = json.dumps(check["params"], sort_keys=True)
        require(row == {k: params if k == "params" else str(v) for k, v in check.items()},
                f"inner selection mismatch: {row['model_id']}")
    require({row["model_id"] for row in actual} == expected.keys(), "missing or duplicate selection IDs")
    return overall, frozen, inner_rank


def checkpoint_paths(models, frozen):
    paths = {path.stem: path for path in (models / "checkpoints").glob("*.joblib")}
    require(paths.keys() == frozen, "checkpoint files differ from frozen methods")
    return paths


def restore_predictions(models, settings, paths, grid, validation, saved):
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    import joblib
    from lightgbm import LGBMRegressor
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        # Use the verified frozen implementation only for inference, not for scoring or selection.
        screen = runpy.run_path(str(models / "screen-source.py"))
        features = screen["history_features"](validation["history"])
        require(features.names == settings["feature_names"], "checkpoint feature schema differs")
        for i, model_id in enumerate(saved["model_id"].tolist()):
            state = joblib.load(paths[model_id])
            _, family, _, params = grid[model_id]
            require(state["family"] == family and state["params"] == params, f"{model_id}: wrong checkpoint config")
            estimator = state.get("estimator")
            if isinstance(estimator, LGBMRegressor):
                estimator.set_params(n_jobs=1)
            pred, copy, gate = screen["predict_model"](state, features, settings["horizon"])
            for key, actual in (("predicted_reads", pred), ("gate_scores", gate)):
                expected = saved[key][i]
                if actual is None:
                    require(np.isnan(expected).all(), f"{model_id}: unexpected saved {key}")
                else:
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-8, err_msg=model_id)
            np.testing.assert_array_equal(copy, saved["copy"][i], err_msg=f"{model_id}: restored actions")


def audit(models, dataset, settings, restore):
    metadata, hashes = verify_inputs(models, dataset, settings)
    cases = load_cases(dataset, metadata)
    train, validation = cases["train"], cases["validation"]
    role = rebuild_split(models, train, metadata, settings)
    grid = expected_grid(settings["regimes"])
    tune = np.flatnonzero(role == "tune")
    inner = read_predictions(models / "inner-tune-predictions.npz", train, tune, grid)
    inner_scores = independent_scores(inner, train["synthetic"][tune])
    verify_scores(models / "inner-scores.csv", inner_scores)
    overall, frozen, ranks = verify_selection(models, settings, grid, inner_scores, role, train["synthetic"])
    paths = checkpoint_paths(models, frozen)

    external = read_predictions(models / "validation-predictions.npz", validation,
                                np.arange(len(validation["truth"])), {key: grid[key] for key in frozen})
    external_scores = independent_scores(external, validation["synthetic"])
    verify_scores(models / "validation-scores.csv", external_scores)
    if restore:
        restore_predictions(models, settings, paths, grid, validation, external)
    return {
        "status": "passed",
        "scope": "Existing development data and offered pre-mutation read-equivalent utility proxies, not measured RDMA utility.",
        "hashes": hashes,
        "checkpoint_sha256": {model: digest(path) for model, path in sorted(paths.items())},
        "checkpoint_restore": "matched saved validation forecasts and decisions" if restore else "not requested",
        "checkpoint_limit": "Artifact checks do not independently attest which rows were used to fit a checkpoint.",
        "inner_split_counts": {
            domain: {key: int(np.count_nonzero(take & (role == key))) for key in ("fit", "tune", "purged")}
            for domain, take in (("public", ~train["synthetic"]), ("synthetic", train["synthetic"]))
        },
        "inner_choice": overall,
        "all_inner_selection_scores": ranks,
        "frozen_models": sorted(frozen),
        "inner_score_rows": len(inner_scores),
        "validation_score_rows": len(external_scores),
        "negative_validation_net_gain_rows": sum(
            row["net_saved_read_equivalents"] < 0 for row in external_scores.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="completed utility-screen directory")
    parser.add_argument("--dataset", type=Path, help="override the recorded cases.npz path")
    parser.add_argument("--output", type=Path, help="write a new report instead of MODELS/artifact_audit.json")
    parser.add_argument("--restore-checkpoints", action="store_true",
                        help="load trusted joblib files and replay inference, without fitting")
    args = parser.parse_args()
    models = args.models.resolve()
    result = args.output.resolve() if args.output else models / "artifact_audit.json"
    if result.exists():
        parser.error(f"refusing to overwrite {result}; preserve or move the prior audit before rerunning")
    settings = read_json(models / "settings.json")
    dataset = (args.dataset or Path(settings["dataset"])).resolve()
    report = audit(models, dataset, settings, args.restore_checkpoints)
    with result.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {report['inner_score_rows']} inner and {report['validation_score_rows']} validation rows.")
    print(f"Frozen choice: {report['inner_choice']}. Audit: {result}")


if __name__ == "__main__":
    main()
