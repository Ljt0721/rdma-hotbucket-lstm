"""CPU development screen for offered reads before the first bucket mutation."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data/training/replica-severe1024-2026-11-29/cases.npz"
COSTS = np.array([1, 4, 16, 64, 256])
SAVINGS = 0.5
SEED = 42
ALPHA = 0.3
DEMAND_EDGES = (25, 50, 100, 200)
QUIET_EDGES = (2, 4, 6)
SCOPE = "Development only; offered pre-mutation reads and read-equivalent proxies, not measured RDMA utility."


@dataclass
class HistoryFeatures:
    matrix: np.ndarray
    names: list[str]
    get_ewma: np.ndarray
    mutation_ewma: np.ndarray
    write_frequency: np.ndarray
    quiet_age: np.ndarray
    context: int
    effective_windows: float


def history_features(history):
    """All inputs are closed windows, ending strictly before the candidate origin."""
    history = np.asarray(history, dtype=np.float64)
    if (history.ndim != 3 or history.shape[1] != 2 or history.shape[2] < 2
            or not np.isfinite(history).all() or (history < 0).any()):
        raise ValueError("expected finite nonnegative [cases, GET/mutation, closed windows] history")
    gets, mutations = history[:, 0], history[:, 1]
    writes = mutations > 0
    context = gets.shape[1]
    scale = np.maximum(1, np.maximum(gets[:, -1], gets.mean(axis=1)))
    positions = np.arange(1, context + 1)
    quiet_age = context - np.max(np.where(writes, positions, 0), axis=1)
    write_frequency = writes.mean(axis=1)
    weights = ALPHA * (1 - ALPHA) ** np.arange(context - 1, -1, -1)
    weights[0] = (1 - ALPHA) ** (context - 1)
    get_ewma, mutation_ewma = gets @ weights, mutations @ weights
    sequence_features = {
        "relative_get": np.log1p(gets / scale[:, None]),
        "relative_mutation": np.log1p(mutations / scale[:, None]),
        "log_get": np.log1p(gets),
        "log_mutation": np.log1p(mutations),
        "write_present": writes.astype(float),
        "read_fraction": gets / np.maximum(1, gets + mutations),
    }
    summaries = {
        "write_frequency": write_frequency,
        "quiet_age_capped_at_context": quiet_age,
        "adjacent_write_frequency": (writes[:, 1:] & writes[:, :-1]).mean(axis=1),
        "log_get_ewma": np.log1p(get_ewma),
        "log_mutation_ewma": np.log1p(mutation_ewma),
        "get_short_minus_long_log": np.log1p(gets[:, -2:].mean(axis=1)) - np.log1p(gets.mean(axis=1)),
    }
    matrix = np.column_stack([*sequence_features.values(), *summaries.values()])
    names = [f"{name}_lag{lag}" for name in sequence_features for lag in range(context, 0, -1)]
    return HistoryFeatures(
        matrix, names + list(summaries), get_ewma, mutation_ewma, write_frequency, quiet_age,
        context, float(1 / (weights @ weights)),
    )


def is_synthetic(trace):
    return np.char.startswith(np.asarray(trace, dtype=str), "synthetic-")


@dataclass
class InnerSplit:
    fit: np.ndarray
    tune: np.ndarray
    purged: np.ndarray
    source_cuts: dict
    fit_series: list[str]
    tune_series: list[str]


def purged_inner_split(trace, origin, sources, horizon, seed=SEED):
    trace, origin = np.asarray(trace, dtype=str), np.asarray(origin)
    if (trace.ndim != 1 or origin.shape != trace.shape or origin.dtype.kind not in "iu"
            or (origin < 0).any() or horizon <= 0):
        raise ValueError("malformed trace/origin/horizon")
    synthetic = is_synthetic(trace)
    unknown = set(trace[~synthetic]) - sources.keys()
    if unknown:
        raise ValueError(f"missing source boundaries: {sorted(unknown)}")
    fit = np.zeros(len(trace), dtype=bool)
    tune = fit.copy()
    source_cuts = {}
    for name, source in sources.items():
        train_end = int(source["train_end"])
        cut = 3 * train_end // 4
        take = trace == name
        if (origin[take] + horizon > train_end).any():
            raise ValueError(f"{name}: label runs past train_end")
        fit[take] = origin[take] + horizon <= cut
        tune[take] = origin[take] >= cut
        source_cuts[name] = {
            "train_end": train_end, "cut": cut, "fit": int(fit[take].sum()),
            "tune": int(tune[take].sum()), "purged": int((take & ~(fit | tune)).sum()),
        }

    series = np.random.default_rng(seed).permutation(np.unique(trace[synthetic]))
    if len(series) == 1:
        raise ValueError("synthetic split needs at least two independent series")
    count = 3 * len(series) // 4
    fit_series, tune_series = sorted(series[:count].tolist()), sorted(series[count:].tolist())
    fit[synthetic] = np.isin(trace[synthetic], fit_series)
    tune[synthetic] = np.isin(trace[synthetic], tune_series)
    return InnerSplit(fit, tune, ~(fit | tune), source_cuts, fit_series, tune_series)


def poisson_survival_reads(get_rate, write_rate, horizon):
    """Constant within-origin rates: integrate GET intensity until Poisson invalidation."""
    write_rate = np.asarray(write_rate, dtype=float)
    exposure = np.full(write_rate.shape, horizon, dtype=float)
    np.divide(-np.expm1(-horizon * write_rate), write_rate, out=exposure, where=write_rate > 0)
    return get_rate * exposure


def table_indices(features):
    return (np.digitize(features.get_ewma, DEMAND_EDGES), np.digitize(features.quiet_age, QUIET_EDGES))


def prefix_table(features, truth, fit, prior):
    demand, quiet = (index[fit] for index in table_indices(features))
    shape = len(DEMAND_EDGES) + 1, len(QUIET_EDGES) + 1
    count, sums = np.zeros(shape), np.zeros(shape)
    np.add.at(count, (demand, quiet), 1)
    np.add.at(sums, (demand, quiet), truth)
    parent = (sums.sum(axis=1) + prior * truth.mean()) / (count.sum(axis=1) + prior)
    return (sums + prior * parent[:, None]) / (count + prior)


def candidate_grid():
    return {
        "prefix-mean": [{"prior": n} for n in (16, 64)],
        "lightgbm": [{"leaves": n} for n in (7, 15)],
        "hist-gradient": [{"leaves": n} for n in (7, 15)],
        "weighted-logistic": [{"regularization_c": c} for c in (0.1, 1.0)],
    }


BASELINES = {
    "never-copy": {},
    "always-copy-eligible": {},
    "ewma": {},
    "write-aware-ewma": {},
    "poisson-ewma": {"prior_write_rate": 0.05, "prior_windows": 1},
}


def fit_model(family, params, features, truth, fit, jobs):
    state = {"family": family, "params": params}
    if family in BASELINES:
        return state
    x, y = features.matrix[fit], truth[fit]
    if family == "prefix-mean":
        state["table"] = prefix_table(features, y, fit, params["prior"])
    elif family == "lightgbm":
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            n_estimators=100, num_leaves=params["leaves"], max_depth=5, learning_rate=0.05,
            min_child_samples=32, reg_lambda=1.0, random_state=SEED, n_jobs=jobs,
            device_type="cpu", verbosity=-1,
        )
        model.fit(x, y, feature_name=features.names)
        state["estimator"] = model
    elif family == "hist-gradient":
        from sklearn.ensemble import HistGradientBoostingRegressor

        state["estimator"] = HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=params["leaves"], max_depth=5, learning_rate=0.05,
            min_samples_leaf=32, l2_regularization=1.0, early_stopping=False, random_state=SEED,
        ).fit(x, y)
    elif family == "weighted-logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        gates = []
        for cost in COSTS:
            gain = SAVINGS * y - cost
            nonzero = gain != 0
            labels, weight = gain[nonzero] > 0, np.abs(gain[nonzero])
            if len(np.unique(labels)) < 2:
                gates.append(float(labels[0]) if len(labels) else 0.5)
                continue
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=params["regularization_c"], solver="lbfgs", max_iter=300),
            )
            model.fit(x[nonzero], labels, logisticregression__sample_weight=weight / weight.mean())
            gates.append(model)
        state["gates"] = gates
    else:
        raise ValueError(f"unknown family: {family}")
    return state


def predict_model(state, features, horizon):
    """Return (point forecast or None, decisions by cost, gate scores or None)."""
    family, params = state["family"], state["params"]
    n = len(features.matrix)
    if family == "always-copy-eligible":
        return None, np.ones((n, len(COSTS)), dtype=bool), None
    if family == "weighted-logistic":
        scores = np.column_stack([
            np.full(n, model) if isinstance(model, float) else model.predict_proba(features.matrix)[:, 1]
            for model in state["gates"]
        ])
        return None, scores > 0.5, scores
    if family == "never-copy":
        pred = np.zeros(n)
    elif family == "ewma":
        pred = horizon * features.get_ewma
    elif family == "write-aware-ewma":
        context = features.context
        hazard = (context * features.write_frequency + 0.5) / (context + 1)
        pred = features.get_ewma * np.sum((1 - hazard[:, None]) ** np.arange(1, horizon + 1), axis=1)
    elif family == "poisson-ewma":
        exposure = params["prior_windows"]
        effective_windows = features.effective_windows
        rate = effective_windows * features.mutation_ewma + exposure * params["prior_write_rate"]
        pred = poisson_survival_reads(features.get_ewma, rate / (effective_windows + exposure), horizon)
    elif family == "prefix-mean":
        pred = state["table"][table_indices(features)]
    elif family == "lightgbm":
        model = state["estimator"]
        pred = np.maximum(0, model.booster_.predict(features.matrix, num_threads=model.n_jobs))
    elif family == "hist-gradient":
        pred = np.maximum(0, state["estimator"].predict(features.matrix))
    else:
        raise ValueError(f"unknown family: {family}")
    if not np.isfinite(pred).all():
        raise ValueError(f"{family}: nonfinite prediction")
    return pred, SAVINGS * pred[:, None] > COSTS, None


def score_domains(model_id, truth, trace, outputs):
    pred, decisions, _ = outputs
    rows = []
    synthetic = is_synthetic(trace)
    for domain, take in (("public", ~synthetic), ("synthetic", synthetic)):
        if not take.any():
            continue
        y = truth[take]
        errors = None if pred is None else np.abs(pred[take] - y)
        for col, cost in enumerate(COSTS):
            gain = SAVINGS * y - cost
            copy = decisions[take, col]
            harmful, missed = copy & (gain < 0), ~copy & (gain > 0)
            oracle = float(np.maximum(gain, 0).sum())
            net = float(gain[copy].sum())
            rows.append({
                "model_id": model_id, "domain": domain, "cost": int(cost), "cases": len(y),
                "labeled_reads": float(y.sum()),
                "wape_pct": None if errors is None or y.sum() == 0 else float(100 * errors.sum() / y.sum()),
                "mae": None if errors is None else float(errors.mean()),
                "copies": int(copy.sum()), "beneficial_candidates": int((gain > 0).sum()),
                "harmful_copies": int(harmful.sum()), "missed_beneficial": int(missed.sum()),
                "harmful_loss_read_equivalents": float(-gain[harmful].sum()),
                "missed_gain_read_equivalents": float(gain[missed].sum()),
                "net_saved_read_equivalents": net, "oracle_gain_read_equivalents": oracle,
                "oracle_regret_read_equivalents": oracle - net,
            })
    return rows


def selection_score(rows):
    public = [row for row in rows if row["domain"] == "public"]
    if len(public) != len(COSTS):
        raise ValueError("selection requires public inner-tune cases")
    return float(np.mean([
        row["oracle_regret_read_equivalents"] / max(1, row["oracle_gain_read_equivalents"])
        for row in public
    ]))


def read_cases(archive, partition, context):
    history, truth, trace, bucket, origin = (
        archive[f"{partition}_{key}"] for key in ("history", "usable", "trace", "bucket", "origin")
    )
    n = len(history)
    if (history.shape != (n, 2, context) or n == 0
            or any(column.shape != (n,) for column in (truth, trace, bucket, origin))
            or trace.dtype.kind != "U" or origin.dtype.kind not in "iu" or bucket.dtype.kind not in "iu"
            or (origin < context).any() or not np.isfinite(truth).all() or (truth < 0).any()):
        raise ValueError(f"malformed {partition} cases")
    return history, truth.astype(float), trace, bucket, origin


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_predictions(path, outputs, truth, trace, bucket, origin, indices):
    n = len(truth)
    np.savez_compressed(
        path, model_id=np.array(list(outputs)), costs=COSTS, archive_row=indices,
        truth=truth, trace=trace, bucket=bucket, origin=origin,
        predicted_reads=np.stack([np.full(n, np.nan) if p is None else p for p, _, _ in outputs.values()]),
        copy=np.stack([copy for _, copy, _ in outputs.values()]),
        gate_scores=np.stack([
            np.full((n, len(COSTS)), np.nan) if score is None else score for _, _, score in outputs.values()
        ]),
    )


def run_screen(archive, metadata_bytes, output, regimes, jobs, provenance):
    # Avoid unsupported Windows topology probes; native pools are bounded below too.
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(jobs))
    import joblib
    from threadpoolctl import threadpool_limits
    # Load native pools before setting thread limits for fit and inference.
    from lightgbm import LGBMRegressor  # noqa: F401
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401

    metadata = json.loads(metadata_bytes)
    horizon, context = int(metadata["horizon"]), int(metadata["context"])
    history, truth, trace, bucket, origin = read_cases(archive, "train", context)
    split = purged_inner_split(trace, origin, metadata["sources"], horizon)
    synthetic = is_synthetic(trace)
    if not (split.fit & ~synthetic).any() or not (split.tune & ~synthetic).any():
        raise ValueError("public inner-fit and inner-tune must both be nonempty")
    if "mixed" in regimes and not (split.fit & synthetic).any():
        raise ValueError("mixed regime requires synthetic inner-fit cases")

    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    (output / "screen-source.py").write_bytes(source)
    (output / "dataset-metadata.json").write_bytes(metadata_bytes)
    np.savez_compressed(output / "inner-split.npz", fit=split.fit, tune=split.tune, purged=split.purged,
                        trace=trace, bucket=bucket, origin=origin)
    (output / "checkpoints").mkdir()
    inner, selection, models, inner_outputs = [], [], {}, {}

    def assess(family, params, regime, variant, fit):
        model_id = f"{regime}__{family}__{variant:02d}"
        state = fit_model(family, params, features, truth, fit, jobs)
        outputs = predict_model(state, tune_features, horizon)
        rows = score_domains(model_id, truth[split.tune], trace[split.tune], outputs)
        inner.extend(rows)
        inner_outputs[model_id] = outputs
        record = {
            "model_id": model_id, "family": family, "regime": regime, "variant": variant,
            "params": params, "public_inner_fit_cases": int((fit & ~synthetic).sum()),
            "synthetic_inner_fit_cases": int((fit & synthetic).sum()),
            "public_inner_tune_mean_normalized_regret": selection_score(rows),
        }
        selection.append(record)
        return record, state

    def order(record):
        return record["public_inner_tune_mean_normalized_regret"], record["model_id"]

    with threadpool_limits(limits=jobs):
        features = history_features(history)
        tune_features = history_features(history[split.tune])
        for family, params in BASELINES.items():
            record, state = assess(family, params, "shared", 0, np.zeros(len(trace), dtype=bool))
            models[record["model_id"]] = state
        for regime in regimes:
            allowed = ~synthetic if regime == "public-only" else np.ones(len(trace), dtype=bool)
            for family, grid in candidate_grid().items():
                candidates = [
                    assess(family, params, regime, i, split.fit & allowed)[0] for i, params in enumerate(grid)
                ]
                winner = min(candidates, key=order)
                # Refit fixed configurations on all eligible TRAIN, including the inner purge.
                models[winner["model_id"]] = fit_model(family, winner["params"], features, truth, allowed, jobs)

        selected = min(selection, key=order)["model_id"]
        for record in selection:
            record["frozen_for_validation"] = record["model_id"] in models
            record["overall_inner_choice"] = record["model_id"] == selected
        for model_id, state in models.items():
            joblib.dump(state, output / "checkpoints" / f"{model_id}.joblib")

        write_csv(output / "inner-scores.csv", inner)
        write_csv(output / "inner-selection.csv", [
            {**record, "params": json.dumps(record["params"], sort_keys=True)} for record in selection
        ])
        save_predictions(
            output / "inner-tune-predictions.npz", inner_outputs, truth[split.tune], trace[split.tune],
            bucket[split.tune], origin[split.tune], np.flatnonzero(split.tune),
        )
        settings = {
            **provenance, "status": "selection-frozen", "scope": SCOPE,
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "versions": {pkg: version(pkg) for pkg in (
                "numpy", "scikit-learn", "lightgbm", "joblib", "threadpoolctl"
            )},
            "seed": SEED, "jobs": jobs, "context": context, "horizon": horizon, "regimes": regimes,
            "costs": COSTS.tolist(), "read_savings": SAVINGS,
            "feature_names": features.names, "ewma_alpha": ALPHA,
            "table_demand_edges": DEMAND_EDGES, "table_quiet_age_edges": QUIET_EDGES,
            "public_split": "cut=floor(3*train_end/4); fit origin+horizon<=cut; tune origin>=cut",
            "source_cuts": split.source_cuts,
            "synthetic_split": "sorted unique TRAIN series IDs, seed-42 permutation, first floor(3*N/4) fit",
            "synthetic_fit_series": split.fit_series, "synthetic_tune_series": split.tune_series,
            "fit_weights": "equal rows, except the gate uses mean-normalized absolute net gain per cost",
            "objective": "public inner-tune mean over costs of (oracle gain - net gain)/max(1, oracle gain)",
            "tie_break": "lexicographically first model_id",
            "selection": "freeze winner per regime/family, plus all baselines; pick overall by same inner score",
            "overall_inner_choice": selected, "configs": selection,
            "refit": "selected learned configs refit on all existing TRAIN rows allowed by their regime",
            "sampling": "row-micro scores on the saved candidate population; upstream caps are retained",
            "validation": "existing external development validation, separate domains, not used for selection",
            "prediction_layout": "model x case [x cost]; NaN means no point forecast or no gate score",
            "gate_score": "utility-weighted classifier score, not a calibrated probability of benefit",
        }
        write_json(output / "settings.json", settings)

        history, truth, trace, bucket, origin = read_cases(archive, "validation", context)
        features = history_features(history)
        validation_outputs = {name: predict_model(state, features, horizon) for name, state in models.items()}
        validation = [
            row for name, outputs in validation_outputs.items() for row in score_domains(name, truth, trace, outputs)
        ]
        write_csv(output / "validation-scores.csv", validation)
        save_predictions(output / "validation-predictions.npz", validation_outputs, truth, trace,
                         bucket, origin, np.arange(len(truth)))
        settings["status"] = "complete"
        write_json(output / "settings.json", settings)
    print(f"Frozen inner choice: {selected}\nExternal development results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="path to cases.npz")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory only")
    parser.add_argument("--regime", choices=("public-only", "mixed", "both"), default="both")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error("--output-dir already exists")
    metadata_path = dataset.with_name("metadata.json")
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    cases = dataset.read_bytes()
    case_hash = hashlib.sha256(cases).hexdigest()
    if case_hash != metadata.get("data_sha256"):
        raise ValueError("cases.npz SHA-256 does not match metadata")
    if metadata.get("label_mode") != "request-order":
        raise ValueError("expected request-order public labels")
    regimes = ["public-only", "mixed"] if args.regime == "both" else [args.regime]
    provenance = {
        "dataset": str(dataset), "dataset_sha256": case_hash, "dataset_metadata": str(metadata_path),
        "dataset_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
    }
    with np.load(BytesIO(cases), allow_pickle=False) as archive:
        run_screen(archive, metadata_bytes, output, regimes, args.jobs, provenance)


if __name__ == "__main__":
    main()
