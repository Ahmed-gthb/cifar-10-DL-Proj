"""
Requirement 3, Approach 2 — End-to-End Deep Learning.

The same pre-trained backbone is used but now as a complete, integrated
classifier.  Training happens in two phases:
  Phase 1 Warm-up: freeze backbone, train only the dense head.
  Phase 2 Fine-tune: unfreeze backbone, use a very low LR.

Metrics: Accuracy, Precision, Recall, F-measure, Confusion Matrix.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from config import Config


class Approach2_E2E:

    def __init__(self, e2e_model, cfg: Config):
        self.model = e2e_model
        self.cfg   = cfg
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)

    def _build_callbacks(self):
        ckpt_path = os.path.join(self.cfg.CHECKPOINT_DIR, "e2e_best.h5")
        return [
            tf.keras.callbacks.ModelCheckpoint(
                ckpt_path, monitor="val_accuracy",
                save_best_only=True, verbose=1, save_format="h5"
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5,
                restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=3, min_lr=1e-7, verbose=1
            ),
        ]

    def _train(self, train_ds, val_ds):
        callbacks = self._build_callbacks()

        print(f"\n  Phase 1  Warm-up (frozen backbone, {self.cfg.EPOCHS} epochs)…")
        # Freeze backbone layers during warm-up so it is a fixed feature extractor
        for layer in self.model.layers:
            if hasattr(layer, "layers"):          
                layer.trainable = False
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(self.cfg.LEARNING_RATE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        warmup_epochs = max(3, self.cfg.EPOCHS // 4)
        history_warmup = self.model.fit(
            train_ds, validation_data=val_ds,
            epochs=warmup_epochs, callbacks=callbacks, verbose=1
        )

        print(f"\n  Phase 2 Fine-tuning (all layers, LR={self.cfg.FINE_TUNE_LR})…")
        for layer in self.model.layers:
            layer.trainable = True #remove freeze
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(self.cfg.FINE_TUNE_LR),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        fine_tune_epochs = self.cfg.EPOCHS - warmup_epochs
        history_finetune = self.model.fit(
            train_ds, validation_data=val_ds,
            epochs=fine_tune_epochs, callbacks=callbacks, verbose=1,
            initial_epoch=warmup_epochs
        )

        return history_warmup, history_finetune

    # Evaluation

    def _evaluate(self, test_ds, y_true):
        y_pred_prob = self.model.predict(test_ds, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)

        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        cm   = confusion_matrix(y_true, y_pred)

        print(f"\n  [Approach 2 – E2E] Test Results:")
        print(f"    Accuracy  : {acc:.4f}")
        print(f"    Precision : {prec:.4f}")
        print(f"    Recall    : {rec:.4f}")
        print(f"    F-measure : {f1:.4f}")
        print(f"\n  Classification Report:\n"
              f"{classification_report(y_true, y_pred, target_names=Config.CLASSES)}")

        self._plot_cm(cm)
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "cm": cm}

    def _plot_cm(self, cm):
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                    xticklabels=Config.CLASSES, yticklabels=Config.CLASSES, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("Confusion Matrix – Approach 2 (End-to-End DL)")
        path = os.path.join(self.cfg.OUTPUT_DIR, "cm_Approach2_E2E.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"    Confusion matrix saved → {path}")

    def _plot_learning_curves(self, h_warm, h_fine):
        acc  = h_warm.history["accuracy"]     + h_fine.history["accuracy"]
        vacc = h_warm.history["val_accuracy"] + h_fine.history["val_accuracy"]
        loss = h_warm.history["loss"]         + h_fine.history["loss"]
        vloss= h_warm.history["val_loss"]     + h_fine.history["val_loss"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(acc,  label="Train Acc");  ax1.plot(vacc, label="Val Acc")
        ax1.set_title("Accuracy – Approach 2 E2E")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
        ax1.axvline(len(h_warm.history["accuracy"])-1,
                    color="gray", linestyle="--", label="Fine-tune start")
        ax1.legend(); ax1.grid(True)

        ax2.plot(loss,  label="Train Loss"); ax2.plot(vloss, label="Val Loss")
        ax2.set_title("Loss – Approach 2 E2E")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
        ax2.axvline(len(h_warm.history["loss"])-1,
                    color="gray", linestyle="--", label="Fine-tune start")
        ax2.legend(); ax2.grid(True)

        plt.tight_layout()
        path = os.path.join(self.cfg.OUTPUT_DIR, "learning_curves_E2E.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"    Learning curves saved → {path}")

    def run(self, train_ds, val_ds, test_ds):
        t0 = time.time()
        h_warm, h_fine = self._train(train_ds, val_ds)
        train_time = time.time() - t0
        print(f"\n  E2E total training time: {train_time:.1f}s")

        self._plot_learning_curves(h_warm, h_fine)

        y_true = np.concatenate([y.numpy() for _, y in test_ds])
        results = self._evaluate(test_ds, y_true)
        results["train_time"] = train_time
        return results
