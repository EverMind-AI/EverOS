import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import type {
  AgentEndEvent,
  BeforePromptBuildEvent,
  BeforePromptBuildResult,
  OpenClawPluginApi,
  PluginHookAgentContext,
} from "../src/openclaw-types.js";
import type { ProvisionOptions, ProvisionResult } from "../src/provision.js";
import { register, registerWithMemoryIdentity, resolveUserId } from "../src/register.js";
import type { AddRequest, SearchRequest } from "../src/types.js";

// A fake host `api` that records every wiring call register() makes. register()
// only touches `api` (and reads env/config); it never calls the registered
// service's start(), so no EverOS spawn / network happens here.
interface OnCall {
  event: string;
  handler: unknown;
  opts?: unknown;
}
interface Recorder {
  api: OpenClawPluginApi;
  capabilities: unknown[];
  onCalls: OnCall[];
  services: { id: string; start: unknown; stop: unknown }[];
  warnings: string[];
}

function recorder(conversationAccessGranted = true): Recorder {
  const capabilities: unknown[] = [];
  const onCalls: OnCall[] = [];
  const services: { id: string; start: unknown; stop: unknown }[] = [];
  const warnings: string[] = [];
  const api = {
    id: "evermind-ai-everos",
    name: "OpenClaw Memory — EverOS",
    config: {
      plugins: {
        entries: {
          "evermind-ai-everos": {
            hooks: { allowConversationAccess: conversationAccessGranted, allowPromptInjection: true },
          },
        },
      },
    },
    logger: {
      info() {},
      warn(message: string) {
        warnings.push(message);
      },
      error() {},
    },
    on(event: string, handler: unknown, opts?: unknown) {
      onCalls.push({ event, handler, opts });
    },
    registerMemoryCapability(capability: unknown) {
      capabilities.push(capability);
    },
    registerService(service: { id: string; start: unknown; stop: unknown }) {
      services.push(service);
    },
  } as unknown as OpenClawPluginApi;
  return { api, capabilities, onCalls, services, warnings };
}

test("register: claims the memory slot with an EMPTY capability, exactly once", () => {
  const r = recorder();
  register(r.api);
  assert.equal(r.capabilities.length, 1);
  // Empty on purpose (see register.ts) — populating a field would spawn a competing store.
  assert.equal(Object.keys(r.capabilities[0] as object).length, 0);
});

test("register: wires OpenClaw 2.0 media plus four lifecycle hooks exactly once", () => {
  const r = recorder();
  register(r.api);
  const events = r.onCalls.map((c) => c.event).sort();
  assert.deepEqual(events, ["agent_end", "before_prompt_build", "before_reset", "message_received", "session_end"]);
  assert.equal(new Set(events).size, events.length); // no duplicate registrations
});

test("register: without the explicit grant, media is not registered and the user is warned", () => {
  const r = recorder(false);
  register(r.api);
  assert.ok(!r.onCalls.some((call) => call.event === "message_received"));
  assert.ok(r.warnings.some((message) => message.includes("memory recall and capture are disabled")));
});

test("register: warns when OpenClaw 2.0 prompt injection is explicitly disabled", () => {
  const r = recorder();
  const cfg = r.api.config as {
    plugins: { entries: { "evermind-ai-everos": { hooks: { allowPromptInjection: boolean } } } };
  };
  cfg.plugins.entries["evermind-ai-everos"].hooks.allowPromptInjection = false;
  register(r.api);
  assert.ok(r.warnings.some((message) => message.includes("allowPromptInjection is false")));
});

test("register: before_prompt_build gets the 5s recall budget; the others pass no opts", () => {
  const r = recorder();
  register(r.api);
  const byEvent = new Map(r.onCalls.map((c) => [c.event, c]));
  assert.deepEqual(byEvent.get("before_prompt_build")?.opts, { timeoutMs: 5000 });
  assert.equal(byEvent.get("message_received")?.opts, undefined);
  assert.equal(byEvent.get("agent_end")?.opts, undefined);
  assert.equal(byEvent.get("session_end")?.opts, undefined);
  assert.equal(byEvent.get("before_reset")?.opts, undefined);
});

test("register: every hook handler is a function", () => {
  const r = recorder();
  register(r.api);
  for (const c of r.onCalls) assert.equal(typeof c.handler, "function", `${c.event} handler`);
});

for (const userMemoryEnabled of [true, false]) {
  test(`register: user memory enabled=${userMemoryEnabled} controls recall and capture over HTTP`, async (t) => {
    // Isolate host configuration from any live EverOS deployment.
    const configKeys = [
      "EVEROS_OC_BASE_URL",
      "EVEROS_OC_USER_ID",
      "EVEROS_OC_AGENT_ID",
      "EVEROS_OC_USER_MEMORY_ENABLED",
    ];
    const savedEnv = configKeys.map((key) => [key, process.env[key]] as const);
    for (const key of configKeys) delete process.env[key];
    t.after(() => {
      for (const [key, value] of savedEnv) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
    });
    const searches: SearchRequest[] = [];
    const adds: AddRequest[] = [];
    const server = createServer(async (req, res) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(Buffer.from(chunk));
      const body = JSON.parse(Buffer.concat(chunks).toString());
      let data: unknown;
      if (req.url === "/api/v2/memory/search") {
        searches.push(body);
        data = body.user_id
          ? { profiles: [{ content: "owner-only preference" }] }
          : { agent_skills: [{ content: "agent skill" }] };
      } else if (req.url === "/api/v2/memory/add") {
        adds.push(body);
        data = { status: "accumulated", message_count: body.messages.length };
      } else {
        res.writeHead(404).end();
        return;
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ request_id: "fixture", data }));
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    t.after(() => {
      server.closeAllConnections();
      return new Promise<void>((resolve, reject) => server.close((error) => (error ? reject(error) : resolve())));
    });
    const r = recorder();
    r.api.pluginConfig = {
      EVEROS_OC_BASE_URL: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
      EVEROS_OC_USER_ID: "owner",
      EVEROS_OC_AGENT_ID: "openclaw",
      ...(userMemoryEnabled ? {} : { EVEROS_OC_USER_MEMORY_ENABLED: false }),
    };
    // Use the plugin's actual registered hooks and HTTP client with a local
    // EverOS wire-contract fixture.
    register(r.api);
    const recall = r.onCalls.find((call) => call.event === "before_prompt_build")?.handler as (
      event: BeforePromptBuildEvent,
      ctx: PluginHookAgentContext,
    ) => Promise<BeforePromptBuildResult | void>;
    const capture = r.onCalls.find((call) => call.event === "agent_end")?.handler as (
      event: AgentEndEvent,
      ctx: PluginHookAgentContext,
    ) => Promise<void>;
    const ctx = { sessionId: "group-turn", workspaceDir: "/fixture/project" };
    const result = await recall({ prompt: "group question", messages: [] }, ctx);
    await capture(
      {
        success: true,
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "another participant's message" },
              { type: "image", url: "https://example.invalid/attachment.png", mimeType: "image/png" },
            ],
          },
          { role: "assistant", content: "agent reply" },
        ],
      },
      ctx,
    );
    assert.equal(searches.filter((request) => request.user_id === "owner").length, userMemoryEnabled ? 1 : 0);
    assert.equal(searches.filter((request) => request.agent_id === "openclaw").length, 1);
    assert.ok(result?.prependContext?.includes("agent skill"));
    assert.equal(result?.prependContext?.includes("owner-only preference"), userMemoryEnabled);
    assert.equal(adds.length, 1);
    assert.deepEqual(
      adds[0]?.messages.map((message) => message.sender_id),
      userMemoryEnabled ? ["owner", "openclaw"] : ["openclaw"],
    );
    assert.equal(JSON.stringify(adds).includes("attachment.png"), userMemoryEnabled);
    assert.equal(
      r.onCalls.some((call) => call.event === "message_received"),
      userMemoryEnabled,
    );
  });
}

test("register: registers exactly one provisioning service with start + stop", () => {
  const r = recorder();
  register(r.api);
  assert.equal(r.services.length, 1);
  assert.equal(r.services[0]!.id, "everos-server");
  assert.equal(typeof r.services[0]!.start, "function");
  assert.equal(typeof r.services[0]!.stop, "function");
});

test("register: stop() kills an IN-FLIGHT EverOS start (not just a resolved one)", async () => {
  const r = recorder();
  let killed = 0;
  let settle: ((v: ProvisionResult) => void) | undefined;
  // Mirror real provision: it exposes its kill handle via onStop after it spawns the
  // child (post health-check), and stays pending until healthy — here it never resolves.
  const provisionFn = ((opts: ProvisionOptions) => {
    queueMicrotask(() => opts.onStop?.(() => killed++));
    return new Promise<ProvisionResult>((res) => {
      settle = res;
    });
  }) as never;
  register(r.api, { provisionFn });
  const svc = r.services[0]!;
  (svc.start as (s: unknown) => void)({ logger: r.api.logger });
  await new Promise((res) => setTimeout(res, 0)); // let onStop fire (child "spawned")
  (svc.stop as () => void)(); // gateway shuts down mid-startup
  assert.equal(killed, 1); // the in-flight child was killed, not orphaned
  settle?.({ status: "failed", detail: "cancelled" });
});

test("register: stop() BEFORE the child spawns still cancels it once it does", () => {
  const r = recorder();
  let killed = 0;
  let spawn: (() => void) | undefined;
  const provisionFn = ((opts: ProvisionOptions) => {
    spawn = () => opts.onStop?.(() => killed++); // test controls when the spawn happens
    return new Promise<ProvisionResult>(() => {}); // still starting
  }) as never;
  register(r.api, { provisionFn });
  const svc = r.services[0]!;
  (svc.start as (s: unknown) => void)({ logger: r.api.logger });
  (svc.stop as () => void)(); // stop requested BEFORE onStop has fired
  assert.equal(killed, 0); // nothing spawned yet → nothing to kill
  spawn?.(); // now the child spawns…
  assert.equal(killed, 1); // …and is killed immediately (stop was already requested)
});

test("resolveUserId: config wins, then USER, then USERNAME, then OS, else undefined", () => {
  assert.equal(
    resolveUserId("cfg", { USER: "u", USERNAME: "n" }, () => "os"),
    "cfg",
  );
  assert.equal(
    resolveUserId(undefined, { USER: "u", USERNAME: "n" }, () => "os"),
    "u",
  );
  assert.equal(
    resolveUserId("", { USERNAME: "n" }, () => "os"),
    "n",
  ); // empty cfg falls through
  assert.equal(
    resolveUserId(undefined, {}, () => "os"),
    "os",
  ); // daemon case: OS account saves it
  assert.equal(
    resolveUserId("", {}, () => undefined),
    undefined,
  ); // truly unresolvable
});

test("dynamic identity routes registered HTTP searches and capture by trusted sender", async (t) => {
  const requests: { path: string; body: SearchRequest & AddRequest }[] = [];
  const server = createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(Buffer.from(chunk));
    const body = JSON.parse(Buffer.concat(chunks).toString());
    requests.push({ path: req.url ?? "", body });
    const data = body.user_id
      ? { profiles: [{ content: `preference-${body.user_id}` }] }
      : body.agent_id
        ? { agent_skills: [] }
        : { status: "accumulated", message_count: 1 };
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ request_id: "fixture", data }));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  const host = recorder();
  host.api.pluginConfig = {
    EVEROS_OC_BASE_URL: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    EVEROS_OC_USER_ID: "global_owner",
  };
  registerWithMemoryIdentity(host.api, async ({ senderId }) => ({ userId: senderId }));
  const recall = host.onCalls.find((call) => call.event === "before_prompt_build")?.handler as (
    event: BeforePromptBuildEvent,
    ctx: PluginHookAgentContext,
  ) => Promise<BeforePromptBuildResult | void>;
  const capture = host.onCalls.find((call) => call.event === "agent_end")?.handler as (
    event: AgentEndEvent,
    ctx: PluginHookAgentContext,
  ) => Promise<void>;
  const prompt = { prompt: "recall", messages: [] };
  for (const senderId of ["alice", "bob"]) {
    const ctx = { sessionId: senderId, channel: "telegram", channelId: "chat-42", senderId };
    const result = await recall(prompt, ctx);
    assert.ok(result?.prependContext?.includes(`preference-${senderId}`));
    assert.ok(!result?.prependContext?.includes(senderId === "alice" ? "preference-bob" : "preference-alice"));
    await capture({ success: true, messages: [{ role: "user", content: "test" }] }, ctx);
  }
  await recall(prompt, { sessionId: "unknown" });
  assert.equal(requests.length, 6);
  assert.deepEqual(
    requests.filter((r) => r.path.endsWith("/add")).map((r) => r.body.messages[0]?.sender_id),
    ["alice", "bob"],
  );
  assert.ok(!JSON.stringify(requests).includes("global_owner"));
});
