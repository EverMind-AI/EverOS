import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { markStored, pendingFlushes, readState, statePath } from "../hooks/scripts/lib/state.js";
import { sanitizeId } from "../hooks/scripts/lib/identity.js";

test("a flush reply cannot seal a prompt captured after dispatch", (t) => checkCapture(t, false));
test("the startup sweep leaves a resumed session pending after a new capture", (t) => checkCapture(t, true));

async function checkCapture(t, sweep) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "everos-seal-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  markStored(dir, "s1", "first", "proj");
  if (sweep) {
    const stale = new Date(Date.now() - 45 * 60 * 1000);
    fs.utimesSync(statePath(dir, "s1"), stale, stale);
    markStored(dir, "live", "current", "proj");
  }
  const flushed = [];
  const server = http.createServer(async (req, res) => {
    if (req.url === "/health") return res.end(JSON.stringify({ status: "ok" }));
    let raw = "";
    for await (const part of req) raw += part;
    flushed.push(JSON.parse(raw).session_id);
    markStored(dir, "s1", "second", "proj");
    res.end(JSON.stringify({ data: { status: "extracted" } }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  const child = spawn(process.execPath, [sweep ? "hooks/scripts/session-start.js" : "hooks/scripts/flush.js"], {
    env: {
      PATH: process.env.PATH, HOME: dir,
      EVEROS_CODEX_BASE_URL: `http://127.0.0.1:${server.address().port}`,
      EVEROS_CODEX_DATA_DIR: dir, EVEROS_CODEX_USER_ID: "tester", EVEROS_CODEX_PROJECT_ID: "proj",
    },
  });
  const input = sweep
    ? { session_id: "live", cwd: dir, hook_event_name: "SessionStart", source: "startup" }
    : { session_id: "s1", cwd: dir, hook_event_name: "PreCompact" };
  child.stdin.end(JSON.stringify(input));
  assert.equal(await new Promise((resolve, reject) => child.on("error", reject).on("close", resolve)), 0);
  assert.deepEqual(flushed, ["s1"]);
  assert.deepEqual(readState(dir, "s1").promptIds, ["first", "second"]);
  assert.deepEqual(pendingFlushes(dir, 0).map((item) => item.sessionId).sort(), sweep ? ["live", "s1"] : ["s1"]);
}

test("the startup sweep sanitizes abandoned session IDs before flushing", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "everos-sweep-sanitize-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const rawId = "workspace:sess/1";
  markStored(dir, rawId, "first", "proj");
  const stale = new Date(Date.now() - 45 * 60 * 1000);
  fs.utimesSync(statePath(dir, rawId), stale, stale);

  const flushed = [];
  const server = http.createServer(async (req, res) => {
    if (req.url === "/health") return res.end(JSON.stringify({ status: "ok" }));
    let raw = "";
    for await (const part of req) raw += part;
    flushed.push(JSON.parse(raw).session_id);
    res.end(JSON.stringify({ data: { status: "extracted" } }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());

  const child = spawn(process.execPath, ["hooks/scripts/session-start.js"], {
    env: {
      PATH: process.env.PATH, HOME: dir,
      EVEROS_CODEX_BASE_URL: `http://127.0.0.1:${server.address().port}`,
      EVEROS_CODEX_DATA_DIR: dir, EVEROS_CODEX_USER_ID: "tester", EVEROS_CODEX_PROJECT_ID: "proj",
    },
  });
  child.stdin.end(JSON.stringify({ session_id: "live", cwd: dir, hook_event_name: "SessionStart", source: "startup" }));
  assert.equal(await new Promise((resolve, reject) => child.on("error", reject).on("close", resolve)), 0);
  assert.deepEqual(flushed, [sanitizeId(rawId, "unknown")]);
  assert.equal(readState(dir, rawId).flushed, true);
});
