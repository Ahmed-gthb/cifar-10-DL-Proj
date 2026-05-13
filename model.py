"""
Requirement 2 — DL Model Selection.

Selected backbone: MobileNetV1  (configurable via Config.BACKBONE)
  - Lightweight, fast inference → good for both GPU and CPU
  - Strong ImageNet features → excellent transfer learning baseline
  - Architecture: Depthwise separable convolutions reduce params vs VGG/ResNet
  - Reference: Howard et al. (2017) "MobileNets: Efficient CNNs for Mobile
    Vision Applications" arXiv:1704.04861

Two model objects are built:
  1. feature_model  → backbone only (no top), used by Approach 1 as extractor
  2. e2e_model      → backbone + dense head, used by Approach 2 for fine-tuning
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from config import Config


def _get_backbone(name, img_size, weights="imagenet"):
    h, w = img_size
    input_shape = (h, w, 3)

    if name == "MobileNetV1":
        preprocess = tf.keras.applications.mobilenet.preprocess_input
        base = tf.keras.applications.MobileNet(
            input_shape=input_shape, include_top=False,
            weights=weights, pooling="avg"
        )
    elif name == "ResNet50":
        preprocess = tf.keras.applications.resnet50.preprocess_input
        base = tf.keras.applications.ResNet50(
            input_shape=input_shape, include_top=False,
            weights=weights, pooling="avg"
        )
    elif name == "VGG16":
        preprocess = tf.keras.applications.vgg16.preprocess_input
        base = tf.keras.applications.VGG16(
            input_shape=input_shape, include_top=False,
            weights=weights, pooling="avg"
        )
    elif name == "EfficientNetB0":
        preprocess = tf.keras.applications.efficientnet.preprocess_input
        base = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False,
            weights=weights, pooling="avg"
        )
    else:
        raise ValueError(f"Unknown backbone: {name}. Choose from "
                         "MobileNetV1, ResNet50, VGG16, EfficientNetB0")

    return base, preprocess


def build_model(backbone_name, num_classes, img_size, learning_rate):
    """
    Returns:
        feature_model : backbone (frozen), outputs feature vectors
        e2e_model     : backbone + classification head (trainable)
    """
    base, preprocess_fn = _get_backbone(backbone_name, img_size)

    # Feature-extractor model (Approach 1) 
    inp = layers.Input(shape=(*img_size, 3), name="input_image")
    x   = layers.Lambda(preprocess_fn, name="backbone_preprocess")(inp)
    x   = base(x, training=False)      # frozen backbone
    feature_model = Model(inp, x, name=f"{backbone_name}_feature_extractor")
    feature_model.trainable = False

    print(f"\n  {backbone_name} feature extractor: "
          f"{feature_model.output_shape} feature vectors")

    # End-to-End model (Approach 2) 
    base_e2e, _ = _get_backbone(backbone_name, img_size)
    base_e2e.trainable = True         

    inp2 = layers.Input(shape=(*img_size, 3), name="input_image_e2e")
    x2   = layers.Lambda(preprocess_fn, name="backbone_preprocess_e2e")(inp2)
    x2   = base_e2e(x2, training=True)
    
    x2 = layers.Dropout(0.4, name="dropout")(x2)
    x2 = layers.Dense(256, activation="relu", name="fc_256")(x2)
    x2 = layers.Dropout(0.3, name="dropout2")(x2)
    out = layers.Dense(num_classes, activation="softmax", name="predictions")(x2)

    e2e_model = Model(inp2, out, name=f"{backbone_name}_e2e")
    e2e_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    _print_hyperparameter_table(backbone_name, Config)

    return feature_model, e2e_model


def _print_hyperparameter_table(backbone_name, cfg):
    print("\n── Hyperparameter Table (Requirement 2.3) ────────────────────────")
    rows = [
        ("Backbone",            backbone_name),
        ("Input resolution",    f"{cfg.IMG_SIZE[0]}×{cfg.IMG_SIZE[1]}"),
        ("Pre-trained weights", "ImageNet"),
        ("--- Approach 1 (ML) ---", ""),
        ("SVM kernel",          cfg.SVM_KERNEL),
        ("SVM C",               cfg.SVM_C),
        ("LR C",                cfg.LR_C),
        ("LR max_iter",         cfg.LR_MAX_ITER),
        ("--- Approach 2 (E2E) ---", ""),
        ("Epochs",              cfg.EPOCHS),
        ("Batch size",          cfg.BATCH_SIZE),
        ("Optimizer",           "Adam"),
        ("Learning rate",       cfg.LEARNING_RATE),
        ("Fine-tune LR",        cfg.FINE_TUNE_LR),
        ("Dropout",             "0.4 + 0.3"),
        ("Dense layer",         "256 units, ReLU"),
        ("Output activation",   "Softmax"),
        ("Loss",                "Sparse Categorical Cross-Entropy"),
    ]
    col1 = max(len(r[0]) for r in rows) + 2
    for k, v in rows:
        if k.startswith("---"):
            print(f"  {'─'*50}")
            print(f"  {k}")
        else:
            print(f"  {k:<{col1}}: {v}")
    print("──────────────────────────────────────────────────────────────\n")
