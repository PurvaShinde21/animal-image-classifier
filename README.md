# Animal Image Classifier on AWS

Train a CNN to classify images of dogs, cats, and rabbits. Save the model locally, upload to S3, and deploy a serverless inference API via AWS Lambda + API Gateway.

- Python 3.x (use WSL recommended)
- TensorFlow/Keras
- AWS S3, Lambda, API Gateway (Free Tier)
- Repo paths: Windows `D:\MIT\sem7\ml\animal_image_classifier`, WSL `/mnt/d/MIT/sem7/ml/animal_image_classifier`

## Quickstart (WSL)
1) Open in WSL:
   wsl.exe -e bash -lc "cd /mnt/d/MIT/sem7/ml/animal_image_classifier && pwd"
2) Create venv and install deps:
   python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip && pip install -r requirements.txt
3) Kaggle dataset:
   pip install kaggle && mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   kaggle datasets download -d <owner>/<dataset> -p data --unzip
   Ensure:
   data/train/{cats,dogs,rabbits} and data/val/{cats,dogs,rabbits}
4) Train:
   python src/animal_classifier/train.py
5) Upload model:
   aws s3 cp models/animal_cnn.h5 s3://<bucket>/<key>
6) Deploy Lambda + API Gateway (see lambda/README.md or scripts)

## Repo Structure
- src/animal_classifier/train.py — training entrypoint
- lambda/handler.py — inference handler
- data/ — datasets (gitignored)
- models/ — trained models (gitignored)
- notebooks/, scripts/ — optional utilities

## Notes
- Consider TFLite for Lambda size constraints.
- Keep usage within AWS Free Tier.
