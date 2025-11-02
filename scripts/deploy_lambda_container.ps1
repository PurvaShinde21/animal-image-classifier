param(
  [Parameter(Mandatory=$true)][string]$Region,
  [Parameter(Mandatory=$true)][string]$EcrRepoName,
  [Parameter(Mandatory=$true)][string]$FunctionName,
  [Parameter(Mandatory=$true)][string]$ApiName,
  [Parameter(Mandatory=$true)][string]$Bucket,
  [string]$ModelKey = "animal_cnn.tflite",
  [string]$LabelsKey = "labels.json"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

Push-Location (Resolve-Path "$PSScriptRoot/..")
try {
  # Resolve AWS account id
  Write-Host "Getting AWS account ID..."
  $sts = aws sts get-caller-identity | ConvertFrom-Json
  $AccountId = $sts.Account
  if (-not $AccountId) { throw "Unable to get AWS account ID. Is AWS CLI configured?" }

  # Ensure ECR repo exists
  $repo = $null
  try { $repo = aws ecr describe-repositories --repository-names $EcrRepoName --region $Region | ConvertFrom-Json } catch {}
  if (-not $repo) {
    Write-Host "Creating ECR repo $EcrRepoName in $Region ..."
    aws ecr create-repository --repository-name $EcrRepoName --image-scanning-configuration scanOnPush=true --region $Region | Out-Null
  }

  $ImageTag = (Get-Date -Format 'yyyyMMdd-HHmmss')
  $ImageUri = "$AccountId.dkr.ecr.$Region.amazonaws.com/$EcrRepoName:$ImageTag"

  # ECR login
  Write-Host "Logging in to ECR..."
  aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin "$AccountId.dkr.ecr.$Region.amazonaws.com"

  # Build & push image
  Write-Host "Building Lambda container image..."
  docker build -t $EcrRepoName:`$ImageTag -f lambda/Dockerfile lambda
  docker tag $EcrRepoName:`$ImageTag $ImageUri
  Write-Host "Pushing image $ImageUri ..."
  docker push $ImageUri

  # Ensure IAM role exists with basic and S3 read permissions
  $RoleName = "$FunctionName-role"
  $role = $null
  try { $role = aws iam get-role --role-name $RoleName | ConvertFrom-Json } catch {}
  if (-not $role) {
    Write-Host "Creating IAM role $RoleName ..."
    $trust = @'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "lambda.amazonaws.com" },
      "Action": "sts:AssumeRole"
    }
  ]
}
'@
    aws iam create-role --role-name $RoleName --assume-role-policy-document $trust | Out-Null
    aws iam attach-role-policy --role-name $RoleName --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole | Out-Null
    aws iam attach-role-policy --role-name $RoleName --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess | Out-Null
    Start-Sleep -Seconds 10
  }
  $roleArn = (aws iam get-role --role-name $RoleName | ConvertFrom-Json).Role.Arn

  # Create or update Lambda function
  $fn = $null
  try { $fn = aws lambda get-function --function-name $FunctionName --region $Region | ConvertFrom-Json } catch {}
  if (-not $fn) {
    Write-Host "Creating Lambda function $FunctionName ..."
    aws lambda create-function `
      --function-name $FunctionName `
      --package-type Image `
      --code ImageUri=$ImageUri `
      --role $roleArn `
      --timeout 30 `
      --memory-size 1024 `
      --region $Region | Out-Null
  } else {
    Write-Host "Updating Lambda function code..."
    aws lambda update-function-code --function-name $FunctionName --image-uri $ImageUri --region $Region | Out-Null
  }

  Write-Host "Updating function configuration (env vars)..."
  aws lambda update-function-configuration `
    --function-name $FunctionName `
    --environment Variables={S3_BUCKET=$Bucket,MODEL_KEY=$ModelKey,LABELS_KEY=$LabelsKey} `
    --region $Region | Out-Null

  # Create or update HTTP API (API Gateway v2)
  $apis = aws apigatewayv2 get-apis --region $Region | ConvertFrom-Json
  $api = $apis.Items | Where-Object { $_.Name -eq $ApiName } | Select-Object -First 1
  if (-not $api) {
    Write-Host "Creating HTTP API $ApiName ..."
    $api = aws apigatewayv2 create-api --name $ApiName --protocol-type HTTP --region $Region | ConvertFrom-Json
  }
  $apiId = $api.ApiId

  # Lambda permission for API Gateway
  $sourceArn = "arn:aws:execute-api:$Region:$AccountId:$apiId/*/*/predict"
  try { aws lambda add-permission --function-name $FunctionName --statement-id "apigw-invoke" --action lambda:InvokeFunction --principal apigateway.amazonaws.com --source-arn $sourceArn --region $Region | Out-Null } catch {}

  # Create integration and route
  $integrations = aws apigatewayv2 get-integrations --api-id $apiId --region $Region | ConvertFrom-Json
  $integration = $integrations.Items | Where-Object { $_.IntegrationUri -like "*function:$FunctionName*" } | Select-Object -First 1
  if (-not $integration) {
    $lambdaArn = (aws lambda get-function --function-name $FunctionName --region $Region | ConvertFrom-Json).Configuration.FunctionArn
    $integration = aws apigatewayv2 create-integration `
      --api-id $apiId `
      --integration-type AWS_PROXY `
      --integration-uri $lambdaArn `
      --payload-format-version 2.0 `
      --region $Region | ConvertFrom-Json
  }
  $integrationId = $integration.IntegrationId

  $routes = aws apigatewayv2 get-routes --api-id $apiId --region $Region | ConvertFrom-Json
  $route = $routes.Items | Where-Object { $_.RouteKey -eq "POST /predict" } | Select-Object -First 1
  if (-not $route) {
    aws apigatewayv2 create-route --api-id $apiId --route-key "POST /predict" --target "integrations/$integrationId" --region $Region | Out-Null
  }

  # Deploy stage
  $stages = aws apigatewayv2 get-stages --api-id $apiId --region $Region | ConvertFrom-Json
  $stage = $stages.Items | Where-Object { $_.Name -eq "$default" }
  if (-not $stage) {
    aws apigatewayv2 create-deployment --api-id $apiId --region $Region | Out-Null
  }

  $api = aws apigatewayv2 get-api --api-id $apiId --region $Region | ConvertFrom-Json
  $invokeUrl = $api.ApiEndpoint
  Write-Host "Deployed. Invoke with: POST $invokeUrl/predict"
}
finally {
  Pop-Location
}
