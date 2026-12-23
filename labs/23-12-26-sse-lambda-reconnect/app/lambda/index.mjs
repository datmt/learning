// A stateless SSE feed that survives disconnects.
// Event n is "the event for second n": n = floor(unix time in seconds).
// A new client starts at the current second. A client that reconnects sends
// Last-Event-ID: <m> (the browser does this by itself) and gets every event
// after m at once, then the live ones. The stream never ends on its own:
// the Lambda timeout cuts it, which is the case this lab is about.
const MAX_REPLAY = 100;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nowSec = () => Math.floor(Date.now() / 1000);

export const handler = awslambda.streamifyResponse(async (event, responseStream) => {
  const out = awslambda.HttpResponseStream.from(responseStream, {
    statusCode: 200,
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
  });
  const last = Number(event.headers?.["last-event-id"]);
  const start = Number.isFinite(last) ? Math.max(last + 1, nowSec() - MAX_REPLAY) : nowSec();
  console.log(JSON.stringify({ connect: true, lastEventId: event.headers?.["last-event-id"] ?? null, start, now: nowSec() }));

  out.write("retry: 500\n\n"); // ask the browser to reconnect after 0.5s instead of its default
  let n = start;
  for (;;) {
    while (n <= nowSec()) {
      out.write(`id: ${n}\nevent: tick\ndata: ${JSON.stringify({ n, sent: new Date().toISOString() })}\n\n`);
      n++;
    }
    await sleep(100);
  }
});
