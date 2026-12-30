import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { readState, rememberPrompt, statePath } from "../hooks/scripts/lib/state.js";

const line = (role, text, i) => JSON.stringify({
  timestamp: new Date(Date.UTC(2026, 8, 10, 10, 0, i)).toISOString(),
  type: "response_item",
  payload: {
    type: "message", role,
    content: [{ type: role === "user" ? "input_text" : "output_text", text }],
    internal_chat_message_metadata_passthrough: { turn_id: "t1" },
  },
});

test("a message steered into a running turn does not replace the prompt that started it", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "everos-steer-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const added = [];
  const server = http.createServer(async (req, res) => {
    let raw = "";
    for await (const part of req) raw += part;
    if (req.url.endsWith("/add")) added.push(...JSON.parse(raw).messages);
    res.end(JSON.stringify({ data: {} }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());

  const hook = async (script, input) => {
    const child = spawn(process.execPath, [`hooks/scripts/${script}`], {
      env: {
        PATH: process.env.PATH, HOME: dir,
        EVEROS_CODEX_BASE_URL: `http://127.0.0.1:${server.address().port}`,
        EVEROS_CODEX_DATA_DIR: dir, EVEROS_CODEX_USER_ID: "tester", EVEROS_CODEX_PROJECT_ID: "proj",
      },
    });
    child.stdin.end(JSON.stringify({ session_id: "s1", turn_id: "t1", cwd: dir, ...input }));
    assert.equal(await new Promise((resolve, reject) => child.on("error", reject).on("close", resolve)), 0);
  };
  await hook("recall.js", { hook_event_name: "UserPromptSubmit", prompt: "move the parser to ruff" });
  await hook("recall.js", { hook_event_name: "UserPromptSubmit", prompt: "and keep line length 100" });

  const transcript = path.join(dir, "rollout.jsonl");
  fs.writeFileSync(transcript, [
    line("user", "<environment_context>cwd=/repo</environment_context>", 0),
    line("user", "move the parser to ruff", 1),
    line("assistant", "On it.", 2),
    line("user", "and keep line length 100", 3),
    line("assistant", "Done.", 4),
  ].join("\n"));
  await hook("capture.js", { hook_event_name: "Stop", transcript_path: transcript });

  assert.deepEqual(added.map((m) => [m.role, m.content]), [
    ["user", "move the parser to ruff"],
    ["assistant", "On it."],
    ["user", "and keep line length 100"],
    ["assistant", "Done."],
  ]);
});

test("a turn recorded by an earlier version keeps its prompt when a steer arrives", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "everos-steer-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.mkdirSync(path.dirname(statePath(dir, "s1")), { recursive: true });
  fs.writeFileSync(statePath(dir, "s1"), JSON.stringify({ sessionId: "s1", prompts: { t1: "first" } }));
  rememberPrompt(dir, "s1", "t1", "second");
  rememberPrompt(dir, "s1", "t1", "second");
  assert.deepEqual(readState(dir, "s1").prompts, { t1: ["first", "second"] });
});
