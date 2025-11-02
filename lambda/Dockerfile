FROM public.ecr.aws/lambda/python:3.11

# Install runtime deps (TF Lite runtime is small and works well on Lambda)
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir tflite-runtime numpy pillow boto3

# Copy handler into Lambda task root
COPY handler.py ${LAMBDA_TASK_ROOT}/

# Lambda entrypoint
CMD ["handler.handler"]
