"""Tune closed-window baselines for offered pre-mutation reads on public development data."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np

from ml import utility_screen as screen


ALPHAS = (0.1, 0.3, 0.5, 0.8)
TREND_MULTIPLIERS = (0.0, 0.25, 0.5, 1.0)
PRIOR_RATES = (0.0, 0.05, 0.2)
CONTEXTS = (2, 3, 6)
HORIZON = 3
PRIOR_WINDOWS = 1
WRITE_ALPHA = screen.ALPHA


def candidate_grid():
    ewma = [
        {"context": context, "read_alpha": alpha} for context, alpha in product(CONTEXTS, ALPHAS)
    ]
    survival = [
        {**p, "prior_mutation_rate": rate} for p, rate in product(ewma, PRIOR_RATES)
    ]
    return {
        "ewma": ewma,
        # This extrapolator always uses the last two windows; longer slices duplicate it.
        "last-window-trend": [
            {"context": 2, "multiplier": value} for value in TREND_MULTIPLIERS
        ],
        "write-aware-ewma": survival,
        "poisson-ewma": survival,
    }


def ewma_weights(context, alpha):
    weights = alpha * (1 - alpha) ** np.arange(context - 1, -1, -1)
    weights[0] = (1 - alpha) ** (context - 1)
    return weights


def predict_reads(history, family, params):
    """Return offered reads scored over the next three original windows."""
    context = params["context"]
    if history.ndim != 3 or history.shape[1] != 2 or history.shape[2] < context:
        raise ValueError("expected closed-window count histories with the requested context")
    gets, mutations = history[:, 0, -context:], history[:, 1, -context:]
    if family == "last-window-trend":
        last, prev = gets[:, -1], gets[:, -2]
        return HORIZON * np.maximum(0, last + params["multiplier"] * (last - prev))
    read_rate = gets @ ewma_weights(context, params["read_alpha"])
    if family == "ewma":
        return HORIZON * read_rate

    weights = ewma_weights(context, WRITE_ALPHA)
    exposure = 1 / (weights @ weights)
    prior = params["prior_mutation_rate"]
    if family == "write-aware-ewma":
        # Convert the prior Poisson rate into a probability of at least one write.
        prior_hazard = -np.expm1(-prior)
        hazard = (exposure * ((mutations > 0) @ weights) + PRIOR_WINDOWS * prior_hazard)
        hazard /= exposure + PRIOR_WINDOWS
        alive = (1 - hazard[:, None]) ** np.arange(1, HORIZON + 1)
        return read_rate * alive.sum(axis=1)
    if family == "poisson-ewma":
        rate = (exposure * (mutations @ weights) + PRIOR_WINDOWS * prior) / (exposure + PRIOR_WINDOWS)
        return screen.poisson_survival_reads(read_rate, rate, HORIZON)
    raise ValueError(f"unknown family: {family}")


def forecast(history, family, params):
    reads = predict_reads(history, family, params)
    return reads, screen.SAVINGS * reads[:, None] > screen.COSTS, None


def tune_on_public(history, truth, trace):
    scores, candidates, winners = [], [], {}
    for family, grid in candidate_grid().items():
        family_candidates = []
        for i, params in enumerate(grid):
            model_id = f"{family}__{i:02d}"
            outputs = forecast(history, family, params)
            rows = screen.score_domains(model_id, truth, trace, outputs)
            scores.extend(rows)
            family_candidates.append({
                "model_id": model_id, "family": family, "params": params,
                "public_inner_tune_mean_normalized_regret": screen.selection_score(rows),
            })
        best = min(family_candidates, key=lambda c: (c["public_inner_tune_mean_normalized_regret"], c["model_id"]))
        winners[best["model_id"]] = best
        for candidate in family_candidates:
            candidate["frozen_for_validation"] = candidate is best
        candidates.extend(family_candidates)
    return scores, candidates, winners


def run(archive, metadata_bytes, output, provenance):
    meta = json.loads(metadata_bytes)
    if (meta["context"], meta["horizon"], meta["label_mode"]) != (6, HORIZON, "request-order"):
        raise ValueError("expected six 30-second history bins and three request-order label bins")
    history, truth, trace, bucket, origin = screen.read_cases(archive, "train", meta["context"])
    split = screen.purged_inner_split(trace, origin, meta["sources"], HORIZON)
    public = ~screen.is_synthetic(trace)
    fit, tune, purged = split.fit & public, split.tune & public, split.purged & public
    if not fit.any() or not tune.any():
        raise ValueError("public inner-fit and inner-tune must both be nonempty")
    if not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("invalid TRAIN history counts")

    output.mkdir(parents=True, exist_ok=False)
    snapshots = {}
    for name, source in (
        ("tuner-source.py", Path(__file__)),
        ("utility-screen-source.py", Path(screen.__file__)),
    ):
        content = source.read_bytes()
        (output / name).write_bytes(content)
        snapshots[name] = hashlib.sha256(content).hexdigest()
    (output / "dataset-metadata.json").write_bytes(metadata_bytes)
    np.savez_compressed(output / "inner-split.npz", public_fit=fit, public_tune=tune, public_purged=purged,
                        trace=trace, bucket=bucket, origin=origin)

    # No baseline fits weights on other rows. The inner-fit mask is retained for comparability.
    scores, candidates, winners = tune_on_public(history[tune], truth[tune], trace[tune])
    screen.write_csv(output / "inner-scores.csv", scores)
    screen.write_csv(output / "inner-selection.csv", [
        {**row, "params": json.dumps(row["params"], sort_keys=True)} for row in candidates
    ])
    settings = {
        **provenance, "status": "selection-frozen", "scope": screen.SCOPE, "source_sha256": snapshots,
        "numpy_version": np.__version__, "candidate_count": len(candidates),
        "context_options": CONTEXTS, "horizon": HORIZON, "bin_seconds": 30,
        "time_grid": "Original windows and origins only; no rereading, rebinning, or horizon changes.",
        "read_alphas": ALPHAS, "trend_multipliers": TREND_MULTIPLIERS,
        "prior_mutation_rates_per_window": PRIOR_RATES, "prior_windows": PRIOR_WINDOWS,
        "write_alpha": WRITE_ALPHA, "ewma_effective_exposure": "1/sum(squared normalized EWMA weights)",
        "costs": screen.COSTS.tolist(), "read_savings": screen.SAVINGS,
        "source_cuts": split.source_cuts,
        "public_inner_counts": {"fit": int(fit.sum()), "tune": int(tune.sum()), "purged": int(purged.sum())},
        "split": "utility_screen.purged_inner_split intersected with public TRAIN rows",
        "fit": "None: per-origin estimates from history; no parameters fit on rows in any partition.",
        "objective": "Public inner-tune mean over costs of (oracle gain - net gain)/max(1, oracle gain).",
        "tie_break": "lexicographically first model_id within family",
        "frozen_winners": list(winners.values()),
        "validation": "Existing public and synthetic development domains scored separately after selection.",
        "label": meta["label"],
    }
    screen.write_json(output / "settings.json", settings)

    history, truth, trace, bucket, origin = screen.read_cases(archive, "validation", meta["context"])
    if not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("invalid validation history counts")
    predictions = {
        model_id: forecast(history, winner["family"], winner["params"]) for model_id, winner in winners.items()
    }
    rows = [
        row for model_id, outputs in predictions.items()
        for row in screen.score_domains(model_id, truth, trace, outputs)
    ]
    screen.write_csv(output / "validation-scores.csv", rows)
    screen.save_predictions(output / "validation-predictions.npz", predictions, truth, trace,
                            bucket, origin, np.arange(len(truth)))
    settings["status"] = "complete"
    screen.write_json(output / "settings.json", settings)
    print(f"Screened {len(candidates)} candidates; frozen family winners: {', '.join(winners)}")
    print(f"External development results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=screen.DEFAULT_DATASET, help="path to original cases.npz")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory only")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error("--output-dir already exists")
    metadata_path = dataset.with_name("metadata.json")
    metadata = metadata_path.read_bytes()
    content = dataset.read_bytes()
    case_hash = hashlib.sha256(content).hexdigest()
    if case_hash != json.loads(metadata)["data_sha256"]:
        raise ValueError("cases.npz SHA-256 does not match metadata")
    provenance = {
        "dataset": str(dataset), "dataset_sha256": case_hash, "dataset_metadata": str(metadata_path),
        "dataset_metadata_sha256": hashlib.sha256(metadata).hexdigest(),
    }
    with np.load(BytesIO(content), allow_pickle=False) as archive:
        run(archive, metadata, output, provenance)


if __name__ == "__main__":
    main()
