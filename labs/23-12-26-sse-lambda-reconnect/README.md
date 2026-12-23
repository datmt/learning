# SSE on Lambda that survives the timeout (reconnect with Last-Event-ID)

A Lambda function stream cannot stay open forever: Lambda cuts it at the function timeout. This lab shows that a browser `EventSource` hides the cut by reconnecting, and that the server can resume where the client left off.

Part of the post [Can You Do Server-Sent Events with AWS Lambda and AppSync?](https://datmt.com/cloud-computing/server-sent-events-aws-lambda-vs-appsync-events/). The first lab (Lambda streaming vs AppSync Events) is in [`../23-12-26-sse-lambda-appsync`](../23-12-26-sse-lambda-appsync).

## How it works

- The handler (`app/lambda/index.mjs`) never ends the stream. It sends one event per second; the event id is the unix second.
- The function timeout is 6 seconds (`stream_timeout`), so Lambda ends every connection.
- The handler sends `retry: 500`, so the browser reconnects after 0.5 s instead of its default.
- On reconnect the browser sends `Last-Event-ID` by itself. The handler replays every event after that id (at most 100), then goes live again.
- The function URL CORS config allows the `last-event-id` header.

The feed is stateless on purpose: an event is "the second that just passed", so the server needs no database. A real feed would read missed events from a store (for example DynamoDB) using the id.

## Run it

```bash
cd infra
tofu init
tofu apply
tofu output -raw client_config_json > ../app/client/config.json
cd ../app/client
python3 -m http.server 8080
```

Open http://localhost:8080. The log shows a new `connection #n open` about every 6 seconds, and the summary line should show `missing: 0  duplicates: 0`.

Check the resume with curl (use an id a few seconds in the past):

```bash
curl -sN -H "Last-Event-ID: $(($(date +%s) - 8))" "$(tofu output -raw lambda_url)"
```

Clean up with `tofu destroy`. The function URL has no authentication, so do not leave it running.

## What I saw

Run with OpenTofu 1.13 and AWS provider 6.75, `apply` created 7 resources and `destroy` removed all 7:

- `curl` with no header: the stream ended by itself with HTTP 200 after 7.1 s (the first request included a cold start).
- `curl` with `Last-Event-ID` 8 s in the past: the 8 missed events arrived at once, then one event per second.
- Preflight for `last-event-id`: answered with `Access-Control-Allow-Headers: last-event-id`.
- Headless Chromium, 30 s: 5 connections, 31 events, 0 missing, 0 duplicates, no console errors. Each connection lasted about 5.9 s and the browser took about 0.95 s to reconnect. Each reconnect replayed the one event that fell into that gap.

Not tested: a real 15-minute timeout (I used 6 s), many clients, cost, a feed backed by a real store, other browsers, and what happens if the gap is longer than the 100-event replay limit.
