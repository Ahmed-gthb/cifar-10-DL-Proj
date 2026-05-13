import os
import argparse
from config import Config
from data_loader import CIFAR10DataLoader
from model import build_model
from approach1_ml import Approach1_ML
from approach2_e2e import Approach2_E2E
from analysis import ComparativeAnalysis


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10: DL+ML vs End-to-End DL")
    parser.add_argument("--data_dir", type=str, default="data/train",
                        help="Path to extracted CIFAR-10 train folder")
    parser.add_argument("--labels_csv", type=str, default="data/trainLabels.csv",
                        help="Path to trainLabels.csv")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument("--skip_approach1", action="store_true",
                        help="Skip Approach 1 (SVM/LR) — useful for quick E2E testing") # skip SVM/LR for faster runtime
    args = parser.parse_args()

    Config.EPOCHS = args.epochs
    Config.BATCH_SIZE = args.batch_size

    print("=" * 70)
    print("CIFAR-10 CLASSIFICATION PROJECT")
    print("Approach 1: Pre-trained CNN (feature extractor) + SVM/LR")
    print("Approach 2: Pre-trained CNN (End-to-End fine-tuning)")
    print("=" * 70)
    print(f"\nConfig: backbone={Config.BACKBONE}, epochs={Config.EPOCHS}, "
          f"batch={Config.BATCH_SIZE}, img_size={Config.IMG_SIZE}")

    # Requirement 1: Dataset & Preprocessing 
    print("\n[REQ 1] Loading & Preprocessing Dataset...")
    loader = CIFAR10DataLoader(
        data_dir=args.data_dir,
        labels_csv=args.labels_csv,
        img_size=Config.IMG_SIZE,
        batch_size=Config.BATCH_SIZE,
        val_split=Config.VAL_SPLIT,
        test_split=Config.TEST_SPLIT,
        seed=Config.SEED
    )
    loader.print_metadata()
    train_ds, val_ds, test_ds = loader.get_tf_datasets()

    # Requirement 2: Model Selection 
    print(f"\n[REQ 2] Building {Config.BACKBONE} backbone...")
    feature_model, e2e_model = build_model(
        backbone_name=Config.BACKBONE,
        num_classes=Config.NUM_CLASSES,
        img_size=Config.IMG_SIZE,
        learning_rate=Config.LEARNING_RATE
    )

    results = {}

    # Requirement 3 – Approach 1: Feature Extraction + ML 
    if not args.skip_approach1:
        print("\n[REQ 3 – Approach 1] DL Feature Extraction + ML Classifier")
        app1 = Approach1_ML(feature_model, loader, Config)
        results["approach1"] = app1.run(train_ds, val_ds, test_ds)
    else:
        print("\n[Skipped] Approach 1")

    #  Requirement 3 – Approach 2: End-to-End Fine-tuning 
    print("\n[REQ 3 – Approach 2] End-to-End Deep Learning")
    app2 = Approach2_E2E(e2e_model, Config)
    results["approach2"] = app2.run(train_ds, val_ds, test_ds)

    #  Requirement 4: Comparative Analysis 
    print("\n[REQ 4] Comparative Analysis & Insights")
    analysis = ComparativeAnalysis(results, Config)
    analysis.run()

    print("\n✅ Done! All outputs saved in 'outputs/' folder.")


if __name__ == "__main__":
    main()
