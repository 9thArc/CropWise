"""
CropWise / BeejRakshak - Disease Detection Training Script
------------------------------------------------------------
Trains a leaf-disease image classifier using transfer learning on
MobileNetV2. Designed to be plugged into AIML/disease_detection/.

DATASET LAYOUT EXPECTED (ImageDataGenerator / image_dataset_from_directory style):

    dataset/
        train/
            Tomato___Late_blight/
                img1.jpg
                img2.jpg
            Tomato___healthy/
                ...
            Potato___Early_blight/
                ...
        val/
            Tomato___Late_blight/
            Tomato___healthy/
            ...

Recommended source: PlantVillage dataset (Kaggle: "plantvillage-dataset" or
"new-plant-diseases-dataset"). Download it, split into train/val (80/20 is fine
if not already split), and point --data_dir at the parent folder.

USAGE:
    python train.py --data_dir ./dataset --epochs 15 --img_size 224 --batch_size 32

OUTPUT:
    models/disease_model.keras   <- trained model
    models/class_indices.json    <- maps class index -> disease label
"""

import argparse
import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def build_model(num_classes: int, img_size: int) -> tf.keras.Model:
    base = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # freeze for stage 1

    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model, base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Path to dataset folder containing train/ and val/")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15,
                         help="Epochs for the frozen-base stage")
    parser.add_argument("--fine_tune_epochs", type=int, default=8,
                         help="Additional epochs after unfreezing top layers")
    parser.add_argument("--output_dir", type=str, default="models")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes: {class_names}")

    # Save class mapping immediately so it's never lost
    class_indices = {str(i): name for i, name in enumerate(class_names)}
    with open(os.path.join(args.output_dir, "class_indices.json"), "w") as f:
        json.dump(class_indices, f, indent=2)

    # Light augmentation to reduce overfitting on leaf images
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.1),
    ])

    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    model, base = build_model(num_classes, args.img_size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    checkpoint_path = os.path.join(args.output_dir, "disease_model.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, save_best_only=True, monitor="val_accuracy", mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
    ]

    print("\n=== Stage 1: training classifier head (base frozen) ===")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    print("\n=== Stage 2: fine-tuning top layers of MobileNetV2 ===")
    base.trainable = True
    # Only unfreeze the last ~30 layers to avoid destroying pretrained features
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks,
    )

    model.save(checkpoint_path)
    print(f"\nSaved final model to {checkpoint_path}")
    print(f"Saved class index mapping to {args.output_dir}/class_indices.json")


if __name__ == "__main__":
    main()
