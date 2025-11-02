# AWS Lambda Inference

This Lambda expects the TFLite model and labels in S3 and downloads them on cold start.

- Env vars:
  - S3_BUCKET, MODEL_KEY=animal_cnn.tflite, LABELS_KEY=labels.json
- Request:
  - Either `isBase64Encoded=true` with `body` as image bytes base64
  - Or JSON body `{ "image_b64": "..." }`
- Response: `{ label, confidence, probabilities }`

Packaging options:
- Use `tflite-runtime` with a compatible manylinux wheel, or
- Build a container image for Lambda with TensorFlow Lite if needed.

## Container deployment quickstart

1. Train and upload artifacts:
   - `pwsh scripts/train.ps1`
   - `pwsh scripts/upload_models.ps1 -Bucket <your-bucket> -Region <region>`
2. Build and deploy Lambda + HTTP API (creates ECR repo, IAM role, API Gateway):
   - `pwsh scripts/deploy_lambda_container.ps1 -Region <region> -EcrRepoName animal-cnn -FunctionName animal-cnn-fn -ApiName animal-cnn-api -Bucket <your-bucket>`
3. Test:
   - The script prints the API endpoint. Invoke with `pwsh scripts/invoke_api.ps1 -ApiUrl https://xxxx.execute-api.<region>.amazonaws.com -ImagePath path/to/image.jpg`
