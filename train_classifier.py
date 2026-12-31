import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATASET_PATH = "hand_gestures.npz"
MODEL_OUT_PATH = "gesture_model.joblib"
EXPECTED_FEATURES = 42
TEST_SIZE = 0.20
RANDOM_SEED = 42


def main():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Missing {DATASET_PATH}. Run your collector first.")

    with np.load(DATASET_PATH) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"])

    if X.ndim != 2 or X.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected X shape (N, {EXPECTED_FEATURES}), got {X.shape}. "
            "Keep single-hand and two-hand (84,) datasets separate."
        )

    # Drop any accidental all-zero rows (e.g., if a frame saved before landmarks populated).
    valid_mask = np.linalg.norm(X, axis=1) > 1e-6
    if not np.all(valid_mask):
        dropped = int(np.sum(~valid_mask))
        print(f"Dropping {dropped} all-zero row(s).")
        X = X[valid_mask]
        y = y[valid_mask]

    classes, counts = np.unique(y, return_counts=True)
    print(f"Loaded {len(y)} samples across {len(classes)} classes:")
    for label, count in zip(classes, counts):
        print(f"  {label}: {count}")

    if len(classes) < 2:
        raise ValueError("Need at least 2 classes to train a classifier.")
    if np.min(counts) < 2:
        raise ValueError("Every class needs at least 2 samples for train/test splitting.")

    # stratify=y keeps roughly the same 80/20 ratio inside every class.
    can_stratify = np.min(counts) >= max(2, int(np.ceil(1.0 / TEST_SIZE)))
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y if can_stratify else None,
    )

    candidates = {
        "svm_rbf": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=RANDOM_SEED),
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                early_stopping=True,
                random_state=RANDOM_SEED,
            ),
        ),
    }

    best_name = None
    best_model = None
    best_acc = -1.0

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"\n=== {name} (test accuracy: {acc:.3f}) ===")
        print("Confusion matrix (rows=actual, cols=predicted):")
        print("Labels:", list(clf.classes_))
        print(confusion_matrix(y_test, preds, labels=clf.classes_))
        print(classification_report(y_test, preds, zero_division=0))

        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = clf

    joblib.dump(best_model, MODEL_OUT_PATH)
    print(f"\nSaved best model ({best_name}, acc={best_acc:.3f}) -> {MODEL_OUT_PATH}")


if __name__ == "__main__":
    main()