import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { markStored, pendingFlushes, readState } from "../hooks/scripts/lib/state.js";

test("a flush reply cannot seal a prompt captured after dispatch", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "everos-seal-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  markStored(dir, "s1", "first", "proj");
  const server = http.createServer(async (req, res) => {
    for await (const _part of req) { /* drain the original flush */ }
    markStored(dir, "s1", "second", "proj");
    res.end(JSON.stringify({ data: { status: "extracted" } }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  const child = spawn(process.execPath, ["hooks/scripts/flush.js"], {
    env: {
      PATH: process.env.PATH, HOME: dir,
      EVEROS_CODEX_BASE_URL: `http://127.0.0.1:${server.address().port}`,
      EVEROS_CODEX_DATA_DIR: dir, EVEROS_CODEX_USER_ID: "tester", EVEROS_CODEX_PROJECT_ID: "proj",
    },
  });
  child.stdin.end(JSON.stringify({ session_id: "s1", cwd: dir, hook_event_name: "PreCompact" }));
  assert.equal(await new Promise((resolve, reject) => child.on("error", reject).on("close", resolve)), 0);
  assert.deepEqual(readState(dir, "s1").promptIds, ["first", "second"]);
  assert.deepEqual(pendingFlushes(dir, 0).map((item) => item.sessionId), ["s1"]);
});
