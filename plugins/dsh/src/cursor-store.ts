/** Durable last-captured sequence per session, surviving plugin reloads. */

import { mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'

export interface CursorStore {
  load(key: string): number | undefined
  save(key: string, cursor: number): void
}

interface CursorFile {
  version: 1
  cursors: Record<string, number>
}

export function defaultCursorFile(): string {
  const dshHome = process.env.DSH_HOME?.trim() || join(homedir(), '.dsh')
  return join(dshHome, 'everos-memory-cursors.json')
}

/**
 * A small JSON file of `{ appId:projectId:sessionId -> last captured seq }`.
 * Appends come from one DSH process; reloads read the file back so a live
 * session does not replay its already-captured events.
 */
export class FileCursorStore implements CursorStore {
  private cached: CursorFile | undefined

  constructor(private readonly path: string = defaultCursorFile()) {}

  private read(): CursorFile {
    if (this.cached) return this.cached
    try {
      const raw = JSON.parse(readFileSync(this.path, 'utf8')) as Partial<CursorFile>
      const values =
        raw && typeof raw.cursors === 'object' && raw.cursors !== null ? raw.cursors : {}
      const cursors: Record<string, number> = {}
      for (const [key, value] of Object.entries(values)) {
        if (Number.isSafeInteger(value) && value >= 0) cursors[key] = value
      }
      this.cached = { version: 1, cursors }
    } catch {
      this.cached = { version: 1, cursors: {} }
    }
    return this.cached
  }

  load(key: string): number | undefined {
    return this.read().cursors[key]
  }

  save(key: string, cursor: number): void {
    if (!Number.isSafeInteger(cursor) || cursor < 0) return
    const file = this.read()
    if (file.cursors[key] === cursor) return
    const previous = file.cursors[key]
    file.cursors[key] = cursor
    const temporary = `${this.path}.${process.pid}.tmp`
    try {
      mkdirSync(dirname(this.path), { recursive: true, mode: 0o700 })
      writeFileSync(temporary, JSON.stringify(file), { encoding: 'utf8', mode: 0o600 })
      renameSync(temporary, this.path)
    } catch (error) {
      if (previous === undefined) delete file.cursors[key]
      else file.cursors[key] = previous
      try {
        unlinkSync(temporary)
      } catch {}
      throw error
    }
  }
}
