import assert from 'node:assert/strict'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import test from 'node:test'

import type { Session } from '@deepseek-ai/dsh-session'

import { resolveConfig } from '../src/config.js'
import { type CursorStore, FileCursorStore } from '../src/cursor-store.js'
import type { EverosClient } from '../src/everos-client.js'
import { projectIdOf } from '../src/identity.js'
import { MemoryRuntime } from '../src/memory-runtime.js'
import type { AddRequest } from '../src/types.js'

function temporaryCursorPath(): string {
  const root = mkdtempSync(join(tmpdir(), 'everos-dsh-cursor-'))
  return join(root, 'nested', 'cursors.json')
}

test('persists the last captured sequence across store instances', () => {
  const path = temporaryCursorPath()
  const store = new FileCursorStore(path)

  assert.equal(store.load('dsh:project:session'), undefined)
  store.save('dsh:project:session', 42)

  assert.equal(new FileCursorStore(path).load('dsh:project:session'), 42)
  assert.deepEqual(JSON.parse(readFileSync(path, 'utf8')), {
    version: 1,
    cursors: { 'dsh:project:session': 42 },
  })
  if (process.platform !== 'win32') {
    // The cursor names sessions but contains no message content.
    assert.equal(statSync(path).mode & 0o777, 0o600)
    assert.equal(statSync(dirname(path)).mode & 0o777, 0o700)
  }
})

test('drops invalid cursor entries and recovers from corrupt JSON', () => {
  const path = temporaryCursorPath()
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(
    path,
    JSON.stringify({ version: 1, cursors: { valid: 4, string: '4', negative: -1, float: 1.5 } }),
  )
  const store = new FileCursorStore(path)

  assert.equal(store.load('valid'), 4)
  assert.equal(store.load('string'), undefined)
  assert.equal(store.load('negative'), undefined)
  assert.equal(store.load('float'), undefined)

  const corrupt = temporaryCursorPath()
  mkdirSync(dirname(corrupt), { recursive: true })
  writeFileSync(corrupt, '{not json')
  const recovered = new FileCursorStore(corrupt)
  assert.equal(recovered.load('anything'), undefined)
  recovered.save('anything', 7)
  assert.equal(new FileCursorStore(corrupt).load('anything'), 7)
})

test('a failed save leaves the cached cursor unchanged and removes its temporary file', () => {
  const root = mkdtempSync(join(tmpdir(), 'everos-dsh-cursor-'))
  const path = join(root, 'cursor-directory')
  mkdirSync(path)
  const store = new FileCursorStore(path)

  assert.throws(() => store.save('session', 1))

  assert.equal(store.load('session'), undefined)
  assert.equal(existsSync(`${path}.${process.pid}.tmp`), false)
  rmSync(root, { recursive: true, force: true })
})

class MemoryCursorStore implements CursorStore {
  private readonly cursors = new Map<string, number>()

  load(key: string): number | undefined {
    return this.cursors.get(key)
  }

  save(key: string, cursor: number): void {
    this.cursors.set(key, cursor)
  }
}

test('a new runtime resumes after the persisted cursor instead of replaying captured events', async () => {
  const adds: AddRequest[] = []
  const client = {
    async add(request: AddRequest) {
      adds.push(request)
      return { message_count: request.messages.length, status: 'accumulated' as const }
    },
    async flush() {
      return { status: 'extracted' as const }
    },
  } as unknown as EverosClient
  const events = [
    {
      type: 'user/message',
      seq: 0,
      time: 1,
      data: {
        id: 'u1',
        role: 'user',
        source: { kind: 'user' },
        content: [{ type: 'text', text: 'one' }],
      },
    },
    {
      type: 'user/message',
      seq: 1,
      time: 2,
      data: {
        id: 'u2',
        role: 'user',
        source: { kind: 'user' },
        content: [{ type: 'text', text: 'two' }],
      },
    },
  ]
  const session = {
    id: 'resumed-session',
    firstLiveSeq: 0,
    header: { cwd: '/work/repository', agentPreset: 'coding' },
    snapshotEvents: () => events,
  } as unknown as Session
  const config = resolveConfig({
    autoStart: false,
    flushIdleMs: 60_000,
    flushMessageThreshold: 100,
    flushTokenThreshold: 1_000_000,
  })
  const logger = { info() {}, warn() {} }
  const store = new MemoryCursorStore()

  const first = new MemoryRuntime({ client, config, userId: 'alice', logger, cursorStore: store })
  const cursorKey = `${config.appId}:${projectIdOf(session, config.projectId)}:resumed-session`
  await first.capture(session)
  assert.equal(adds.length, 1)
  assert.equal(store.load(cursorKey), 1)

  const second = new MemoryRuntime({ client, config, userId: 'alice', logger, cursorStore: store })
  await second.capture(session)
  assert.equal(adds.length, 1)

  events.push({
    type: 'user/message',
    seq: 2,
    time: 3,
    data: {
      id: 'u3',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'three' }],
    },
  })
  await second.capture(session)
  assert.equal(adds.length, 2)
  assert.equal(adds[1]?.messages[0]?.content, 'three')
  await second.seal(session)
})
