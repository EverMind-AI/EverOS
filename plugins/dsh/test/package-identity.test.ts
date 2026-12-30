import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

const read = (name: string): string =>
  readFileSync(fileURLToPath(new URL(`../${name}`, import.meta.url)), 'utf8')

interface Manifest {
  engines?: { dsh?: unknown }
  peerDependencies?: Record<string, unknown>
}

// DSH resolves the module to load from `name` in the bundled cordis patch, so a
// rename that misses the patch ships a package the host cannot load.
test('the cordis patch loads the module this package actually publishes', () => {
  const { name } = JSON.parse(read('package.json')) as { name: string }
  const patch = read('cordis.patch.yml')

  assert.match(patch, new RegExp(`^\\s*name: '${name}'$`, 'm'))
})

test('the manifest and lockfile declare one DSH range for host loading and npm peers', () => {
  const manifest = JSON.parse(read('package.json')) as Manifest
  const lock = JSON.parse(read('package-lock.json')) as {
    packages: Record<string, Manifest>
  }
  const range = '>=0.1.0-rc.6 <0.5.0-0'
  const dshPeers = ['@deepseek-ai/dsh-agent', '@deepseek-ai/dsh-llm', '@deepseek-ai/dsh-session']

  assert.equal(manifest.engines?.dsh, range)
  assert.equal(lock.packages['']?.engines?.dsh, range)
  for (const peer of dshPeers) {
    assert.equal(manifest.peerDependencies?.[peer], range)
    assert.equal(lock.packages['']?.peerDependencies?.[peer], range)
  }
})
