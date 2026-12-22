"""Score a held-out baseline prediction CSV against its DeepPK test split."""
import argparse
import json

import numpy as np
import pandas as pd
from common.metrics import compute_metrics, read_preds_csv

SMILES = "smiles_standarized"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_csv")
    parser.add_argument("prediction_csv")
    parser.add_argument("--prob-col", default="label")
    parser.add_argument("--pred-col")
    parser.add_argument("--strict-threshold", action="store_true",
                        help="Classify probabilities strictly above 0.5 as positive.")
    args = parser.parse_args()
    test = pd.read_csv(args.test_csv)
    smiles, prob, _, pred = read_preds_csv(
        args.prediction_csv, smiles_col=SMILES, prob_col=args.prob_col, pred_col=args.pred_col
    )
    if smiles != test[SMILES].astype(str).tolist():
        parser.error("Prediction SMILES and held-out SMILES differ in string or row order.")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        parser.error("Expected a finite toxicity probability in [0, 1] for each test row.")
    if args.pred_col and pred is None:
        parser.error(f"Prediction column {args.pred_col!r} is missing.")
    if pred is None:
        classified = prob > 0.5 if args.strict_threshold else prob >= 0.5
        pred = classified.astype(int)
    scores = compute_metrics(test["label"], pred, prob)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
