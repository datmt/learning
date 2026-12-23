# Server-sent events on AWS: Lambda streaming vs AppSync Events

Two small AWS setups, deployed with OpenTofu (Terraform works too), and a plain HTML page that talks to both:

- **Lambda function URL with response streaming.** The handler sends one `text/event-stream` event per second, and the browser reads it with `EventSource`.
- **AppSync Events API.** The page subscribes to a channel over a WebSocket and publishes a message to it over HTTP.

This is the lab for the post [Can You Do Server-Sent Events with AWS Lambda and AppSync?](https://datmt.com/cloud-computing/server-sent-events-aws-lambda-vs-appsync-events/). AppSync Events uses WebSocket, not SSE. The page shows both side by side so you can compare them.

## Layout

```
app/lambda/index.mjs    streaming handler (Node.js 22, no dependencies)
app/client/index.html   demo page, reads config.json
infra/                  OpenTofu: Lambda, function URL, IAM role, log group, AppSync API, namespace, API key
```

## Run it

You need OpenTofu 1.6+ (or Terraform) and AWS credentials for a test account.

```bash
cd infra
tofu init
tofu apply
tofu output -raw client_config_json > ../app/client/config.json
cd ../app/client
python3 -m http.server 8080
```

Open http://localhost:8080. Nothing to click. The top panel fills with a `tick` event about every second (5 events, then the stream closes). The bottom panel opens the WebSocket, subscribes, publishes 3 events over HTTP and prints each one as it comes back on the socket.

Without the page, you can check the stream with curl. Timestamps show the events really arrive one at a time:

```bash
curl -sN "$(tofu output -raw lambda_url)" | while IFS= read -r l; do echo "$(date -u +%T.%3N) $l"; done
```

## Clean up

```bash
tofu destroy
```

## Notes

- The function URL has no authentication and the AppSync API key is in `config.json`. Both are public while the lab exists. Destroy it when done. `config.json` is git-ignored.
- Optional variables: `region` (default `us-east-1`), `name`, `role_path` and `permissions_boundary_arn` (for accounts that require them), `tags`.
- Tested with OpenTofu 1.13 and AWS provider 6.75. `apply` created 10 resources, `curl` showed 5 events about 1 second apart (`content-type: text/event-stream`), a publish to AppSync returned HTTP 200, and `destroy` removed all 10 resources.
- The demo page itself was tested in headless Chromium against an earlier deployment of the same code. This OpenTofu config was verified with `curl` and the HTTP publish, not by opening the page.
- Not tested: cost, many concurrent clients, reconnection, GraphQL subscriptions.
