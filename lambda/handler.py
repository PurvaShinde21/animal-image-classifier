import os
import json
import base64
import io
from pathlib import Path
from typing import Any, Dict

import boto3
import numpy as np
from PIL import Image

# Try to import TFLite runtime first (smaller for Lambda); fallback to TF Lite if available
try:
    from tflite_runtime.interpreter import Interpreter  # type: ignore
except Exception:  # pragma: no cover
    try:
        import tensorflow as tf  # type: ignore
        Interpreter = tf.lite.Interpreter  # type: ignore
    except Exception as e:  # type: no cover
        Interpreter = None  # type: ignore

s3 = boto3.client('s3')
TMP_DIR = Path('/tmp')
MODEL_LOCAL_PATH = TMP_DIR / 'animal_cnn.tflite'
LABELS_LOCAL_PATH = TMP_DIR / 'labels.json'
IMG_SIZE = (180, 180)

_interpreter = None
_input_details = None
_output_details = None
_labels = None


def _ensure_model_downloaded():
    bucket = os.environ.get('S3_BUCKET')
    model_key = os.environ.get('MODEL_KEY', 'animal_cnn.tflite')
    labels_key = os.environ.get('LABELS_KEY', 'labels.json')
    if not bucket:
        raise RuntimeError('S3_BUCKET env var is required')

    if not MODEL_LOCAL_PATH.exists():
        s3.download_file(bucket, model_key, str(MODEL_LOCAL_PATH))
    if not LABELS_LOCAL_PATH.exists():
        s3.download_file(bucket, labels_key, str(LABELS_LOCAL_PATH))


def _load_interpreter():
    global _interpreter, _input_details, _output_details, _labels
    if _interpreter is not None:
        return
    if Interpreter is None:
        raise RuntimeError('No TFLite interpreter available in this environment')

    _ensure_model_downloaded()

    _interpreter = Interpreter(model_path=str(MODEL_LOCAL_PATH))
    _interpreter.allocate_tensors()
    _input_details = _interpreter.get_input_details()
    _output_details = _interpreter.get_output_details()
    with open(LABELS_LOCAL_PATH, 'r', encoding='utf-8') as f:
        _labels = json.load(f)


def _preprocess(image_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = img.convert('RGB').resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def _predict(image_bytes: bytes) -> Dict[str, Any]:
    _load_interpreter()
    assert _interpreter is not None and _input_details and _output_details and _labels is not None

    x = _preprocess(image_bytes)
    _interpreter.set_tensor(_input_details[0]['index'], x)
    _interpreter.invoke()
    y = _interpreter.get_tensor(_output_details[0]['index'])[0]

    idx = int(np.argmax(y))
    label = _labels[idx]
    confidence = float(y[idx])
    probs = {str(_labels[i]): float(v) for i, v in enumerate(y)}

    return {
        'label': label,
        'confidence': confidence,
        'probabilities': probs,
    }


def _response(status: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        'statusCode': status,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*',
        },
        'body': json.dumps(body),
    }


def handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:  # AWS Lambda entrypoint
    try:
        # Accept either raw base64 body or JSON with image_b64
        if event.get('isBase64Encoded'):
            image_bytes = base64.b64decode(event.get('body', '') or '')
        else:
            body = event.get('body')
            if isinstance(body, str):
                try:
                    body = json.loads(body)
                except Exception:
                    pass
            image_b64 = (body or {}).get('image_b64') if isinstance(body, dict) else event.get('image_b64')
            if not image_b64:
                return _response(400, {'error': 'Missing image_b64 in request body'})
            image_bytes = base64.b64decode(image_b64)

        result = _predict(image_bytes)
        return _response(200, result)
    except Exception as e:
        return _response(500, {'error': str(e)})
