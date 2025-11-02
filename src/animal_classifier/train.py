import os
from pathlib import Path
import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR_TRAIN = PROJECT_ROOT / "data" / "train"
DATA_DIR_VAL = PROJECT_ROOT / "data" / "val"
MODELS_DIR = PROJECT_ROOT / "models"
IMG_SIZE = (180, 180)
BATCH_SIZE = 32
EPOCHS = int(os.getenv("EPOCHS", "10"))
SEED = 1337

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Optional: set memory growth for GPUs
physical_gpus = tf.config.list_physical_devices('GPU')
for gpu in physical_gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


def build_datasets():
    if not DATA_DIR_TRAIN.exists():
        raise FileNotFoundError(f"Missing training data directory: {DATA_DIR_TRAIN}")
    if not DATA_DIR_VAL.exists():
        raise FileNotFoundError(f"Missing validation data directory: {DATA_DIR_VAL}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_TRAIN,
        labels='inferred',
        label_mode='int',
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_VAL,
        labels='inferred',
        label_mode='int',
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False,
    )

    class_names = train_ds.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model(num_classes: int) -> keras.Model:
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1./255)(x)

    x = layers.Conv2D(32, 3, activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def main():
    print("Loading datasets...")
    train_ds, val_ds, class_names = build_datasets()
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    print("Building model...")
    model = build_model(num_classes)
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "animal_cnn_best.h5"),
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
    ]

    print("Training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # Save final Keras model
    keras_path = MODELS_DIR / "animal_cnn.h5"
    model.save(keras_path)
    print(f"Saved Keras model to {keras_path}")

    # Save class labels
    labels_path = MODELS_DIR / "labels.json"
    with open(labels_path, 'w', encoding='utf-8') as f:
        json.dump(class_names, f)
    print(f"Saved labels to {labels_path}")

    # Convert to TFLite for Lambda-friendly inference
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        tflite_path = MODELS_DIR / "animal_cnn.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"Saved TFLite model to {tflite_path}")
    except Exception as e:
        print(f"TFLite conversion failed: {e}")


if __name__ == "__main__":
    main()
