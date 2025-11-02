# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Common commands

- Initialize environment (WSL recommended; see README):
  - WSL bash
    - python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip && pip install -r requirements.txt
  - PowerShell
    - python -m venv .venv
    - . .venv/Scripts/Activate.ps1
    - pip install -U pip && pip install -r requirements.txt

- Download dataset via Kaggle (adjust owner/dataset):
  - pip install kaggle && mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
  - kaggle datasets download -d <owner>/<dataset> -p data --unzip
  - Ensure folders: data/train/{cats,dogs,rabbits}, data/val/{cats,dogs,rabbits}

- Train model (outputs .h5, .tflite, labels.json under models/):
  - python src/animal_classifier/train.py
  - Optional env overrides: EPOCHS=20 python src/animal_classifier/train.py

- Upload artifacts to S3 (used by Lambda):
  - aws s3 cp models/animal_cnn.tflite s3://<bucket>/<key>
  - aws s3 cp models/labels.json s3://<bucket>/<labels-key>

- Run tests (none included yet; pytest caches are ignored in .gitignore):
  - All: pytest -q
  - Single file/test: pytest tests/test_file.py::test_case -q

- Lint/type-check (no configs committed; caches are ignored in .gitignore):
  - Ruff: ruff check .
  - Black (format): black .
  - MyPy: mypy src

## Lambda inference

- Handler: lambda/handler.py
- Required env vars:
  - S3_BUCKET
  - MODEL_KEY (default: animal_cnn.tflite)
  - LABELS_KEY (default: labels.json)
- Request options:
  - isBase64Encoded=true with body as base64 image bytes, or JSON { "image_b64": "..." }
- Response shape: { label, confidence, probabilities }
- Packaging:
  - Prefer tflite-runtime for smaller packages. Wheels are platform-specific; build in a compatible environment or use a container image for Lambda. See lambda/README.md.

## Architecture overview

- Training pipeline (src/animal_classifier/train.py):
  - Loads images from data/train and data/val via tf.keras.utils.image_dataset_from_directory with IMG_SIZE=(180,180), BATCH_SIZE=32.
  - Applies light augmentation (flip/rotation/zoom), simple CNN (Conv/MaxPool/Dropout/Dense) with softmax output.
  - Compiles with Adam, sparse_categorical_crossentropy; callbacks: ModelCheckpoint (val_accuracy) and EarlyStopping (val_loss).
  - Saves: models/animal_cnn.h5, models/labels.json (class_names), and attempts TFLite conversion to models/animal_cnn.tflite.

- Inference (lambda/handler.py):
  - On cold start, downloads model and labels from S3 to /tmp if missing, then initializes a TFLite Interpreter (tflite-runtime preferred; falls back to tf.lite if present).
  - Preprocesses input image to RGB 180x180, normalizes to [0,1], runs inference, returns predicted label, confidence, and per-class probabilities.
  - Configuration via env: S3_BUCKET, MODEL_KEY, LABELS_KEY. Uses boto3 S3 client. Caches interpreter and tensors in module globals to amortize subsequent invocations.

## Project notes (from README)

- Use WSL for local training on Windows; project paths map to /mnt/d/... inside WSL.
- Consider TFLite for Lambda size constraints and to stay within AWS Free Tier.
