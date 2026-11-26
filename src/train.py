import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from data import load_dataset, MODELS, ROOT

Xtr, ytr, Xte, yte = load_dataset()
clf = LogisticRegression(max_iter=1000, C=1.0)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
metrics = {
    "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_features": int(Xtr.shape[1]),
    "accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
    "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
    "confusion_matrix_TN_FP_FN_TP": confusion_matrix(yte, pred).tolist(),
}
np.save(MODELS / "weights.npy", clf.coef_.ravel())
np.save(MODELS / "bias.npy", clf.intercept_)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "plaintext_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
