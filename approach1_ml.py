"""
Requirement 3, Approach 1 — DL Feature Extraction + ML Classifier.

Steps:
  1. Pass all images through the frozen CNN backbone → feature vectors.
  2. Train SVM (linear kernel) and Logistic Regression on those features.
  3. Evaluate on test set → Accuracy, Precision, Recall, F1, Confusion Matrix.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from config import Config


class Approach1_ML:

    def __init__(self, feature_model, loader, cfg: Config):
        self.feature_model = feature_model
        self.loader = loader
        self.cfg = cfg
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    def _extract_features(self, dataset, desc=""):
        # Run all batches through the frozen backbone and collect features.
        print(f"    Extracting features ({desc})…", end="", flush=True)
        features, labels = [], []
        for imgs, lbls in dataset:
            feats = self.feature_model(imgs, training=False)
            features.append(feats.numpy())
            labels.append(lbls.numpy())
        print(" done.")
        return np.concatenate(features), np.concatenate(labels)

    def _evaluate(self, name, y_true, y_pred):
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        cm   = confusion_matrix(y_true, y_pred)

        print(f"\n  [{name}] Test Results:")
        print(f"    Accuracy  : {acc:.4f}")
        print(f"    Precision : {prec:.4f}")
        print(f"    Recall    : {rec:.4f}")
        print(f"    F-measure : {f1:.4f}")
        print(f"\n  Classification Report:\n"
              f"{classification_report(y_true, y_pred, target_names=Config.CLASSES)}")

        self._plot_confusion_matrix(cm, name)

        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "cm": cm}

    def _plot_confusion_matrix(self, cm, name):
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=Config.CLASSES, yticklabels=Config.CLASSES, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix – {name}")
        path = os.path.join(self.cfg.OUTPUT_DIR, f"cm_{name.replace(' ','_')}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"    Confusion matrix saved → {path}")

    def run(self, train_ds, val_ds, test_ds):
        print("\n  Extracting CNN features from all splits…")
        X_train, y_train = self._extract_features(train_ds, "train")
        X_val,   y_val   = self._extract_features(val_ds,   "val")
        X_test,  y_test  = self._extract_features(test_ds,  "test")

        # Combine train+val for ML training
        X_tv = np.concatenate([X_train, X_val])
        y_tv = np.concatenate([y_train, y_val])

        results = {}

        # SVM 
        print(f"\n  Training SVM (kernel={self.cfg.SVM_KERNEL}, C={self.cfg.SVM_C})…")
        t0 = time.time()
        svm = SVC(kernel=self.cfg.SVM_KERNEL, C=self.cfg.SVM_C, random_state=self.cfg.SEED)
        svm.fit(X_tv, y_tv)
        svm_time = time.time() - t0
        print(f"    SVM training time: {svm_time:.1f}s")
        y_pred_svm = svm.predict(X_test)
        results["SVM"] = self._evaluate("Approach1 SVM", y_test, y_pred_svm)
        results["SVM"]["train_time"] = svm_time

        # Logistic Regression
        print(f"\n  Training Logistic Regression (C={self.cfg.LR_C}, "
              f"max_iter={self.cfg.LR_MAX_ITER})…")
        t0 = time.time()
        lr = LogisticRegression(
            C=self.cfg.LR_C, max_iter=self.cfg.LR_MAX_ITER,
            solver="lbfgs", multi_class="multinomial",
            random_state=self.cfg.SEED, n_jobs=-1
        )
        lr.fit(X_tv, y_tv)
        lr_time = time.time() - t0
        print(f"    LR  training time: {lr_time:.1f}s")
        y_pred_lr = lr.predict(X_test)
        results["LR"] = self._evaluate("Approach1 LR", y_test, y_pred_lr)
        results["LR"]["train_time"] = lr_time

        return results
