"""Compute test-set metrics, write artifacts/metrics.json, exit 1 if accuracy is below the threshold."""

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
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # Quality gate: a non-zero exit stops CI before the model is shipped.
    threshold = cfg["gate"]["min_accuracy"]
    accuracy = metrics["accuracy"]
    if accuracy < threshold:
        print(f"FAIL: accuracy {accuracy:.4f} < {threshold}")
        return 1
    print(f"PASS: accuracy {accuracy:.4f} >= {threshold}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
