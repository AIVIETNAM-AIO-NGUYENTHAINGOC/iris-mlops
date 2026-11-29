"""Compute test-set metrics and exit 1 if accuracy or F1 is below its threshold."""

import json
import sys

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from train import ARTIFACTS, load_config, split_data


def main() -> int:
    cfg = load_config()
    _, X_test, _, y_test = split_data(cfg)
    model = joblib.load(ARTIFACTS / "model.joblib")
    y_pred = model.predict(X_test)
    metrics = {
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, average="macro"),
    }
    print(json.dumps(metrics, indent=2))

    # Quality gate: a non-zero exit stops CI before the model is shipped.
    failed = False
    for name in ("accuracy", "f1"):
        value, threshold = metrics[name], cfg["gate"][f"min_{name}"]
        passed = value >= threshold
        print(f"{'PASS' if passed else 'FAIL'}: {name} {value:.4f} {'>=' if passed else '<'} {threshold}")
        failed = failed or not passed
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
