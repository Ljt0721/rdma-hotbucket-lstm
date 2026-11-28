"""Evaluate both label-training cohorts against one common ordered-label truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from ml.replica_survival import decision_scores, score, usable_reads
from ml.screen_forecasters import csv_rows, digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-dataset", "ordered-dataset", "control", "corrected", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    old = np.load(args.old_dataset / "cases.npz", allow_pickle=False)
    ordered = np.load(args.ordered_dataset / "cases.npz", allow_pickle=False)
    for key in old.files:
        if not key.endswith("_usable"):
            np.testing.assert_array_equal(old[key], ordered[key], err_msg=key)
    truth = usable_reads(ordered["validation_future"], ordered["validation_prefix_gets"])
    np.testing.assert_array_equal(truth, ordered["validation_usable"])
    public = ~np.char.startswith(ordered["validation_trace"], "synthetic-")
    rows, utility, selected, hashes = [], [], [], {}
    for cohort, root, dataset in (("window-start-control", args.control, args.old_dataset),
                                  ("request-order-corrected", args.corrected, args.ordered_dataset)):
        settings = json.loads((root / "settings.json").read_text())
        if settings["dataset_sha256"] != digest(dataset / "cases.npz"):
            raise ValueError("cohort dataset differs")
        predictions = np.load(root / "predictions.npz", allow_pickle=False)
        np.testing.assert_array_equal(predictions["truth"], np.load(dataset / "cases.npz")["validation_usable"])
        hashes[cohort] = {"settings": digest(root / "settings.json"), "predictions": digest(root / "predictions.npz")}
        histories = json.loads((root / "training_history.json").read_text())
        for kind in ("lstm", "gru", "mlp"):
            chosen = min((k for k in histories if k.startswith(kind + "-seed")),
                         key=lambda k: min(r["validation_score"] for r in histories[k]))
            selected.append({"cohort": cohort, "kind": kind, "model": chosen,
                             "selection_score": min(r["validation_score"] for r in histories[chosen])})
        for name in predictions.files:
            if name == "truth": continue
            for domain, mask in (("public", public), ("synthetic", ~public), ("combined", np.ones(len(truth), dtype=bool))):
                rows.append({"cohort": cohort, "model": name, "domain": domain,
                             **score(truth[mask], predictions[name][mask])})
                for value in decision_scores(truth[mask], predictions[name][mask]):
                    utility.append({"cohort": cohort, "model": name, "domain": domain, **value})
    csv_rows(out / "common-truth-metrics.csv", rows)
    csv_rows(out / "common-truth-utility-proxy.csv", utility)
    csv_rows(out / "selected-models.csv", selected)
    meta = json.loads((args.ordered_dataset / "metadata.json").read_text())
    write_json(out / "audit.json", dict(status="passed", source_sha256=digest(__file__), sources=hashes,
        original_rows=sum(r["request_order"]["accepted_rows"] for r in meta["sources"].values()),
        out_of_order_pairs=sum(r["request_order"]["out_of_order_timestamp_pairs"] for r in meta["sources"].values()),
        public_cases=int(public.sum()), public_changed_labels=int((old["validation_usable"][public] != truth[public]).sum()),
        old_public_useful_reads=float(old["validation_usable"][public].sum()),
        ordered_public_useful_reads=float(truth[public].sum()),
        scope="Identical observed inputs/cases/splits/synthetic counts; labels and validation selection targets differ. All reported scores share ordered truth. Development data, no untouched-test or measured KV speedup claim. Utility assumes half of useful offered reads can be served by a replica; not physical time."))


if __name__ == "__main__": main()
