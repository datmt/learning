output "lambda_url" {
  value = aws_lambda_function_url.sse.function_url
}

# tofu output -raw client_config_json > ../app/client/config.json
output "client_config_json" {
  value = jsonencode({ lambdaUrl = aws_lambda_function_url.sse.function_url })
}
