import assert from 'node:assert/strict'
import test from 'node:test'

import type { UserMessage } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'

import { captureMessagesSince } from '../src/capture.js'
import { buildRecallQuery } from '../src/recall.js'

function userMessage(id: string, text: string): UserMessage {
  return {
    id,
    role: 'user',
    content: [{ type: 'text', text }],
    source: { kind: 'user' },
  } as unknown as UserMessage
}

function userEvent(seq: number, id: string, text: string): unknown {
  return { type: 'user/message', seq, time: seq + 1, data: userMessage(id, text) }
}

function sessionWith(events: readonly unknown[]): Session {
  return {
    id: 'performance-session',
    firstLiveSeq: 0,
    header: { cwd: '/work/repository', agentPreset: 'coding' },
    snapshotEvents: () => events,
  } as unknown as Session
}

function countingEvents(events: readonly unknown[]): {
  events: readonly unknown[]
  reads: () => number
} {
  let reads = 0
  const counted = new Proxy(events, {
    get(target, property, receiver) {
      if (typeof property === 'string' && /^(0|[1-9]\d*)$/u.test(property)) reads += 1
      return Reflect.get(target, property, receiver)
    },
  })
  return { events: counted, reads: () => reads }
}

test('capture starts at the cursor instead of rescanning the whole session log', () => {
  const raw = Array.from({ length: 20_000 }, (_, seq) =>
    userEvent(seq, `m-${seq}`, `message ${seq}`),
  )
  const counting = countingEvents(raw)

  captureMessagesSince(sessionWith(counting.events), raw.length - 2, 'alice', undefined, 1_000)

  assert.ok(counting.reads() < 100, `capture read ${counting.reads()} events`)
})

test('recall reads only the recent direct user events it needs', () => {
  const raw = Array.from({ length: 20_000 }, (_, seq) =>
    userEvent(seq, `m-${seq}`, `message ${seq}`),
  )
  const counting = countingEvents(raw)
  const current = userMessage('current', 'current task')

  const query = buildRecallQuery(sessionWith(counting.events), [current], 3, 2_000)

  assert.ok(counting.reads() < 20, `recall read ${counting.reads()} events`)
  assert.match(query, /message 19998/u)
  assert.match(query, /message 19999/u)
  assert.match(query, /current task$/u)
})

test('queryN bounds the direct user messages in the query', () => {
  const events = Array.from({ length: 100 }, (_, seq) =>
    userEvent(seq, `m-${seq}`, `message ${seq}`),
  )
  const current = userMessage('current', 'current task')

  assert.equal(buildRecallQuery(sessionWith(events), [current], 1, 2_000), 'current task')
  assert.equal(
    buildRecallQuery(sessionWith(events), [current], 2, 2_000),
    'message 99\ncurrent task',
  )
})

test('capture resolves a tool call from before the cursor when its result arrives later', () => {
  const events = [
    {
      type: 'tool/call',
      seq: 0,
      time: 1,
      data: { callId: 'call-1', name: 'read_file', arguments: '{}' },
    },
    {
      type: 'tool/result',
      seq: 1,
      time: 2,
      data: {
        message: {
          id: 'result-1',
          role: 'tool',
          source: { kind: 'tool' },
          toolCallId: 'call-1',
          content: [{ type: 'text', text: 'file contents' }],
        },
      },
    },
  ]

  const capture = captureMessagesSince(sessionWith(events), 0, 'alice', undefined, 1_000)

  assert.equal(capture.messages.length, 1)
  assert.equal(capture.messages[0]?.item.sender_name, 'read_file')
})
