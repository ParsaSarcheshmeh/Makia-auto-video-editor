import test from 'node:test'
import assert from 'node:assert/strict'
import { RELEASE_API, checkStableRelease, compareStableTags, parseStableRelease, stableTag } from '../src/lib/updates.ts'

const base = 'https://github.com/ParsaSarcheshmeh/Video-Editor/releases'

function fixture(tag = 'v0.2.0') {
  return {
    tag_name: tag, draft: false, prerelease: false, html_url: `${base}/tag/${tag}`,
    body: '<script>must not be rendered</script>',
    assets: ['VideoStudio-Setup.run', 'VideoStudio-Setup.run.sha256'].map((name) => ({
      name, size: 7, state: 'uploaded', browser_download_url: `${base}/download/${tag}/${name}`,
    })),
  }
}

test('stable version compared by numeric segments; previews, unsafe tags and ambiguous versions rejected', () => {
  assert.equal(stableTag('v0.10.0'), 'v0.10.0')
  assert.ok(compareStableTags('v0.10.0', 'v0.9.99') > 0)
  assert.equal(compareStableTags('v1.2.4', 'v1.2.4'), 0)
  assert.ok(compareStableTags('v0.2.0', 'v1.1.1') < 0)
  for (const invalid of ['1.2.3', 'v01.2.3', 'v1.2.3-rc.1', 'v1.2.3\n', 'v1.2.3/..', 'v100000000.0.0', undefined]) {
    assert.equal(stableTag(invalid), null)
  }
})

test('requires the exact official stable tag, release notes URL and one uploaded installer/checksum pair', () => {
  const ok = fixture()
  assert.deepEqual(parseStableRelease(ok), { tag: ok.tag_name, notesUrl: ok.html_url })
  for (const invalid of [
    null, [], fixture('v0.2.0-beta'), { ...ok, draft: true }, { ...ok, prerelease: true }, { ...ok, draft: undefined },
    { ...ok, html_url: 'https://example.com/v0.2.0' }, { ...ok, assets: [ok.assets[0]] },
    { ...ok, assets: [ok.assets[0], ok.assets[0], ok.assets[1]] },
    { ...ok, assets: [{ ...ok.assets[0], size: 0 }, ok.assets[1]] },
    { ...ok, assets: [{ ...ok.assets[0], browser_download_url: ok.assets[0].browser_download_url + '?redirect=yes' }, ok.assets[1]] },
    { ...ok, assets: [{ ...ok.assets[0], browser_download_url: ok.assets[0].browser_download_url.replace('v0.2.0', 'v0.1.0') }, ok.assets[1]] },
    { ...ok, assets: [ok.assets[0], { ...ok.assets[1], state: 'starter' }] },
  ]) assert.equal(parseStableRelease(invalid), null)
})

test('only metadata from the pinned origin is requested without credentials, referrer or redirects', async () => {
  const controller = new AbortController()
  let count = 0
  const result = await checkStableRelease(controller.signal, async (input, init) => {
    count++
    assert.equal(input, RELEASE_API)
    assert.equal(init?.credentials, 'omit')
    assert.equal(init?.referrerPolicy, 'no-referrer')
    assert.equal(init?.redirect, 'error')
    assert.equal(init?.signal?.aborted, false)
    return Response.json(fixture())
  })
  assert.equal(result.tag, 'v0.2.0')
  assert.equal(count, 1)
})

test('network, absent release, rate limit, and invalid data remain recoverable', async () => {
  const signal = new AbortController().signal
  const responses = [
    [new Response('', { status: 404 }), 'missing'],
    [new Response('', { status: 429 }), 'limited'],
    [new Response('', { status: 403 }), 'limited'],
    [new Response('', { status: 500 }), 'network'],
    [Response.json({}), 'invalid'],
    [new Response('<html>'), 'invalid'],
  ] as const
  for (const [response, reason] of responses) {
    await assert.rejects(checkStableRelease(signal, async () => response), { reason })
  }
})

test('an in-flight check is cancelled when the owner unmounts', async () => {
  const controller = new AbortController()
  const pending = checkStableRelease(controller.signal, async (_input, init) => new Promise((_resolve, reject) => {
    init?.signal?.addEventListener('abort', () => reject(new DOMException('cancelled', 'AbortError')), { once: true })
  }))
  controller.abort()
  await assert.rejects(pending, { reason: 'network' })
})

test('rejects oversized media even when length is absent or understated and cancels stream', async () => {
  let cancelled = false
  const body = new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(new Uint8Array(512 * 1024 + 1)) },
    cancel() { cancelled = true },
  })
  await assert.rejects(checkStableRelease(new AbortController().signal, async () =>
    new Response(body, { headers: { 'Content-Length': '1' } })), { reason: 'invalid' })
  assert.equal(cancelled, true)
  await assert.rejects(checkStableRelease(new AbortController().signal, async () =>
    new Response('small body', { headers: { 'Content-Length': '524289' } })), { reason: 'invalid' })
  await assert.rejects(checkStableRelease(new AbortController().signal, async () =>
    new Response(Uint8Array.from([0xff, 0xff]))), { reason: 'invalid' })
})
