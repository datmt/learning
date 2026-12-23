// Streams 5 server-sent events, one per second, then closes. Lambda response streaming (function URL, RESPONSE_STREAM).
export const handler = awslambda.streamifyResponse(async (event, responseStream) => {
  const out = awslambda.HttpResponseStream.from(responseStream, {
    statusCode: 200,
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
  });
  for (let i = 1; i <= 5; i++) {
    const t = new Date().toISOString();
    console.log(JSON.stringify({ sse_event: i, t }));          // CloudWatch copy, to cross-check the page
    out.write(`id: ${i}\nevent: tick\ndata: ${JSON.stringify({ n: i, t })}\n\n`);
    if (i < 5) await new Promise((r) => setTimeout(r, 1000));
  }
  out.end();
});
