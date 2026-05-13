"""
Requirement 1 — Dataset loading, preprocessing, augmentation, and splitting.

CIFAR-10 from Kaggle:
  data/train ← extracted train.7z  (50 000 PNG images named 1.png … 50000.png)
  data/trainLabels.csv ← id,label columns
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


class CIFAR10DataLoader:

    CLASS_MAP = {
        "airplane": 0, "automobile": 1, "bird": 2, "cat": 3, "deer": 4,
        "dog": 5, "frog": 6, "horse": 7, "ship": 8, "truck": 9,
    }

    def __init__(self, data_dir, labels_csv, img_size=(224, 224),
                 batch_size=32, val_split=0.15, test_split=0.15, seed=42):
        self.data_dir   = data_dir
        self.img_size   = img_size
        self.batch_size = batch_size
        self.seed       = seed

        df = pd.read_csv(labels_csv)
        df["filepath"] = df["id"].apply(
            lambda x: os.path.join(data_dir, f"{x}.png")
        )
        df["label_int"] = df["label"].map(self.CLASS_MAP)

        df = df[df["filepath"].apply(os.path.exists)].reset_index(drop=True)

        filepaths = df["filepath"].values
        labels    = df["label_int"].values

        self.total_samples = len(filepaths)
        self.class_dist    = df["label"].value_counts().to_dict()

        X_tmp, X_test, y_tmp, y_test = train_test_split(
            filepaths, labels,
            test_size=test_split,
            stratify=labels,
            random_state=seed
        )
        
        val_ratio_adjusted = val_split / (1.0 - test_split)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp,
            test_size=val_ratio_adjusted,
            stratify=y_tmp,
            random_state=seed
        )

        self.X_train, self.y_train = X_train, y_train
        self.X_val,   self.y_val   = X_val,   y_val
        self.X_test,  self.y_test  = X_test,  y_test

        print(f"  Split → train: {len(X_train)} | val: {len(X_val)} | test: {len(X_test)}")

    def _load_and_preprocess(self, filepath, label):
        img = tf.io.read_file(filepath)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, self.img_size)
        img = tf.cast(img, tf.float32) / 255.0   
        return img, label

    def _augment(self, img, label):
        """
          • Random horizontal flip  → helps with left-right symmetric objects
          • Random brightness       → lighting condition variability
          • Random contrast         → colour robustness
          • Random hue              → colour invariance
          • Random crop + resize    → scale / position invariance
        """
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.2)
        img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
        img = tf.image.random_hue(img, max_delta=0.1)

        pad_h = int(self.img_size[0] * 0.1)
        pad_w = int(self.img_size[1] * 0.1)
        img = tf.image.resize_with_crop_or_pad(
            img,
            self.img_size[0] + pad_h,
            self.img_size[1] + pad_w
        )
        img = tf.image.random_crop(img, size=[self.img_size[0], self.img_size[1], 3])

        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    def _make_dataset(self, filepaths, labels, augment=False, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(filepaths), seed=self.seed)
        ds = ds.map(self._load_and_preprocess,
                    num_parallel_calls=tf.data.AUTOTUNE)
        if augment:
            ds = ds.map(self._augment, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    def get_tf_datasets(self):
        train_ds = self._make_dataset(self.X_train, self.y_train,
                                      augment=True, shuffle=True)
        val_ds   = self._make_dataset(self.X_val,   self.y_val)
        test_ds  = self._make_dataset(self.X_test,  self.y_test)
        return train_ds, val_ds, test_ds

    def print_metadata(self):
        """Requirement 1 – Dataset Metadata."""
        print("\n── Dataset Metadata ──────────────────────────────────────────")
        print(f"  Source         : Kaggle CIFAR-10 (train.7z + trainLabels.csv)")
        print(f"  Problem domain : Image classification (10 classes)")
        print(f"  Total samples  : {self.total_samples}")
        print(f"  Image resolution: {self.img_size[0]}×{self.img_size[1]} px (resized), "
              f"original 32×32 px")
        print(f"  Color channels : 3 (RGB)")
        print(f"  Num classes    : 10")
        print(f"  Classes        : {list(self.CLASS_MAP.keys())}")
        print(f"  Class distribution (first 5): "
              f"{dict(list(self.class_dist.items())[:5])}")
        print(f"  Data split     : ~70 % train / 15 % val / 15 % test")
        print(f"  Preprocessing  : resize → [0,1] normalisation")
        print(f"  Augmentation   : flip, brightness, contrast, crop, rotation")
        print("──────────────────────────────────────────────────────────────\n")
