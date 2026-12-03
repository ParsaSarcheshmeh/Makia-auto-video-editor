import test from 'node:test'
import assert from 'node:assert/strict'
import { DEFAULT_LOOK, LOOKS, parseAppearance, parseLook } from '../src/lib/theme.ts'

test('a stored look is used when it is one of ours', () => {
  for (const l of LOOKS) assert.equal(parseLook(l.id), l.id)
})

test('anything else falls back to the default look', () => {
  for (const bad of [null, undefined, '', 'indigo', 'EMBER', 42, {}]) assert.equal(parseLook(bad), DEFAULT_LOOK)
})

test('every look has three swatch colours and a unique id', () => {
  assert.equal(new Set(LOOKS.map((l) => l.id)).size, LOOKS.length)
  for (const l of LOOKS) {
    assert.equal(l.swatch.length, 3)
    for (const c of l.swatch) assert.match(c, /^#[0-9a-f]{6}$/)
  }
})

test('appearance preserves explicit choices and otherwise follows the OS', () => {
  for (const appearance of ['light', 'dark']) assert.equal(parseAppearance(appearance), appearance)
  for (const bad of ['system', 'night', 'LIGHT', null, undefined, 0, {}]) assert.equal(parseAppearance(bad), 'system')
})
