"""
Requirement 4 — Comparative Analysis and Insights.

Generates bar charts comparing all metrics across both approaches,
then prints a structured conclusion addressing the 4 guidance questions.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class ComparativeAnalysis:

    def __init__(self, results: dict, cfg):
        self.results = results
        self.cfg     = cfg
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    def _plot_metric_comparison(self):
        metrics = ["accuracy", "precision", "recall", "f1"]
        labels  = metrics
        
        series = {}
        r = self.results

        if "approach1" in r:
            if "SVM" in r["approach1"]:
                series["App1-SVM"] = [r["approach1"]["SVM"][m] for m in metrics]
            if "LR" in r["approach1"]:
                series["App1-LR"]  = [r["approach1"]["LR"][m]  for m in metrics]
        if "approach2" in r:
            series["App2-E2E"] = [r["approach2"][m] for m in metrics]

        if not series:
            return

        x     = np.arange(len(metrics))
        width = 0.25
        n     = len(series)
        offsets = np.linspace(-(n-1)*width/2, (n-1)*width/2, n)
        colors  = ["steelblue", "seagreen", "darkorange"]

        fig, ax = plt.subplots(figsize=(11, 6))
        for i, (name, vals) in enumerate(series.items()):
            bars = ax.bar(x + offsets[i], vals, width, label=name,
                          color=colors[i % len(colors)], alpha=0.85, edgecolor="white")
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xlabel("Metric"); ax.set_ylabel("Score")
        ax.set_title("Comparative Analysis — Approach 1 vs Approach 2", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"])
        ax.set_ylim(0, 1.1); ax.legend(); ax.grid(axis="y", alpha=0.4)

        plt.tight_layout()
        path = os.path.join(self.cfg.OUTPUT_DIR, "metric_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Bar chart saved → {path}")

    def _plot_training_time(self):
        names, times = [], []

        r = self.results
        if "approach1" in r:
            if "SVM" in r["approach1"]:
                names.append("App1-SVM"); times.append(r["approach1"]["SVM"]["train_time"])
            if "LR" in r["approach1"]:
                names.append("App1-LR");  times.append(r["approach1"]["LR"]["train_time"])
        if "approach2" in r:
            names.append("App2-E2E"); times.append(r["approach2"]["train_time"])

        if not names:
            return

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(names, times, color=["steelblue", "seagreen", "darkorange"][:len(names)],
                      alpha=0.85, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                    f"{h:.1f}s", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("Training Time (seconds)")
        ax.set_title("Training Time Comparison")
        ax.grid(axis="y", alpha=0.4)
        plt.tight_layout()
        path = os.path.join(self.cfg.OUTPUT_DIR, "training_time_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Training time chart saved → {path}")

    def _print_conclusion(self):
        r = self.results

        best_a1_name, best_a1_acc = "N/A", 0.0
        if "approach1" in r:
            for k in ["SVM", "LR"]:
                if k in r["approach1"] and r["approach1"][k]["accuracy"] > best_a1_acc:
                    best_a1_acc  = r["approach1"][k]["accuracy"]
                    best_a1_name = k

        a2_acc = r["approach2"]["accuracy"] if "approach2" in r else 0.0

        print("\n" + "=" * 70)
        print("REQUIREMENT 4 — CONCLUSION & INSIGHTS")
        print("=" * 70)

        # Q1: Performance comparison
        print("\n[Q1]How did the performance of the traditional ML classifier (based on DL-based learned features) compare to the performance of the end-to-end deep learning model? :")
        if "approach2" in r and "approach1" in r:
            diff = a2_acc - best_a1_acc
            winner = "Approach 2 (E2E)" if diff > 0 else f"Approach 1 ({best_a1_name})"
            print(f"  • Best Approach-1 ({best_a1_name}): {best_a1_acc:.4f}")
            print(f"  • Approach-2 (E2E):               {a2_acc:.4f}")
            print(f"  • Accuracy gap: {abs(diff):.4f} → {winner} wins")
            if abs(diff) < 0.02:
                print("  • The gap is small (<2 %), meaning pre-trained features alone")
                print("    are highly competitive without full fine-tuning overhead.")
            elif diff > 0:
                print("  • End-to-end fine-tuning allows the model to adapt its")
                print("    representations to CIFAR-10's specific patterns, explaining")
                print("    the accuracy improvement.")

        # Q2: Advantages / Limitations
        print("\n[Q2] What are the observed advantages or limitations of using pre-trained DL models as fixed feature extractors for traditional ML algorithms versus allowing the model to learn and classify in a single integrated pipeline?:")
        print("  Advantages:")
        print("   ✓ Faster training — no backprop through the backbone")
        print("   ✓ Fewer compute resources — suitable for CPU-only environments")
        print("   ✓ Lower risk of catastrophic forgetting")
        print("   ✓ Works well when labelled data is limited")
        print("  Limitations:")
        print("   ✗ Features are generic (ImageNet) — not task-specific")
        print("   ✗ Cannot adapt to domain-specific low-level patterns (e.g.,")
        print("     CIFAR-10 32×32 textures differ from ImageNet 224×224 photos)")
        print("   ✗ Performance ceiling lower than full fine-tuning")

        # Q3: Training time efficiency
        print("\n[Q3] Which approach proved to be more efficient in terms of training time? :")
        if "approach1" in r and "approach2" in r:
            a1_t = min(
                r["approach1"].get("SVM", {}).get("train_time", 9999),
                r["approach1"].get("LR",  {}).get("train_time", 9999)
            )
            a2_t = r["approach2"]["train_time"]
            ratio = a2_t / max(a1_t, 1)
            print(f"  • Approach-1 ML training: ~{a1_t:.1f}s (after feature extraction)")
            print(f"  • Approach-2 E2E training: ~{a2_t:.1f}s  ({ratio:.1f}× slower)")
            print("  • Approach 1 is significantly faster to train once features")
            print("    are extracted. Feature extraction itself is a one-time cost.")

        # Q4: Recommendation
        print("\n[Q4] Based on your findings, which strategy would you recommend for a resource constrained environment (e.g., mobile or edge computing) versus a high-performance environment? :")
        print("  Resource-constrained (mobile / edge computing):")
        print("   → Approach 1 (CNN feature extractor + SVM/LR)")
        print("     Reasons: lower RAM, no GPU required for the ML step, faster")
        print("     inference if the backbone is quantised (e.g., MobileNet INT8).")
        print("  High-performance (GPU server / cloud):")
        print("   → Approach 2 (End-to-End fine-tuning)")
        print("     Reasons: higher accuracy potential, the model adapts its entire")
        print("     representation hierarchy to the target dataset, and GPU memory")
        print("     makes the longer training time acceptable.")
        print("=" * 70 + "\n")

    # ── Main ──────────────────────────────────────────────────────────────

    def run(self):
        self._plot_metric_comparison()
        self._plot_training_time()
        self._print_conclusion()
