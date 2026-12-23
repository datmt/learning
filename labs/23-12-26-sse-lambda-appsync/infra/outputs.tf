output "lambda_url" {
  description = "Public function URL that streams server-sent events."
  value       = aws_lambda_function_url.sse.function_url
}

output "appsync_http_host" {
  value = aws_appsync_api.events.dns["HTTP"]
}

output "appsync_realtime_host" {
  value = aws_appsync_api.events.dns["REALTIME"]
}

# Contains the API key, so it is marked sensitive.
# Write it for the demo page with: tofu output -raw client_config_json > ../app/client/config.json
output "client_config_json" {
  sensitive = true
  value = jsonencode({
    lambdaUrl       = aws_lambda_function_url.sse.function_url
    appsyncHttp     = aws_appsync_api.events.dns["HTTP"]
    appsyncRealtime = aws_appsync_api.events.dns["REALTIME"]
    apiKey          = aws_appsync_api_key.demo.key
  })
}
