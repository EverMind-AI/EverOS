import assert from "node:assert/strict";
import test from "node:test";

import { createClient } from "../hooks/scripts/lib/everos.js";
import { truncateMiddle } from "../hooks/scripts/lib/transcript.js";

test("half an emoji left by trimming is replaced before the request leaves", async () => {
  const sent = [];
  const client = createClient({
    baseUrl: "http://x",
    fetchImpl: async (_url, init) => {
      sent.push(JSON.parse(init.body));
      return new Response(JSON.stringify({ request_id: "r", data: {} }));
    },
  });
  const content = truncateMiddle(`${"x".repeat(6)}\u{1f680}${"y".repeat(20)}`, 10);
  assert.ok(content.startsWith("xxxxxx\ud83d\n"));

  await client.add({ session_id: "s", messages: [{ content }] });
  await client.search({ user_id: "me", query: "\u{1f680} ok \ud83d" });

  assert.ok(sent[0].messages[0].content.startsWith("xxxxxx\ufffd\n"));
  assert.equal(sent[1].query, "\u{1f680} ok \ufffd");
});
