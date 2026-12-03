const REPOSITORY = 'ParsaSarcheshmeh/Video-Editor'
export const RELEASE_API = `https://api.github.com/repos/${REPOSITORY}/releases/latest`
const RELEASE_HOME = `https://github.com/${REPOSITORY}/releases`
const TAG = /^v(0|[1-9][0-9]{0,7})\.(0|[1-9][0-9]{0,7})\.(0|[1-9][0-9]{0,7})$/
const MAX_METADATA_BYTES = 512 * 1024
const ASSETS = ['VideoStudio-Setup.run', 'VideoStudio-Setup.run.sha256'] as const

export type StableRelease = { tag: string; notesUrl: string }

export function stableTag(value: unknown): string | null {
  return typeof value === 'string' && TAG.test(value) && !/\s/.test(value) ? value : null
}

export function compareStableTags(a: string, b: string): number {
  const left = a.slice(1).split('.').map(Number)
  const right = b.slice(1).split('.').map(Number)
  return left[0] - right[0] || left[1] - right[1] || left[2] - right[2]
}

const record = (value: unknown): value is Record<string, unknown> => (
  typeof value === 'object' && value !== null && !Array.isArray(value)
)

/** Releases are display metadata only. Never use remote HTML, navigate to asset URLs or run downloaded code. */
export function parseStableRelease(value: unknown): StableRelease | null {
  if (!record(value) || value.draft !== false || value.prerelease !== false) return null
  const tag = stableTag(value.tag_name)
  if (!tag || !Array.isArray(value.assets)) return null
  const assets = value.assets
  const notesUrl = `${RELEASE_HOME}/tag/${tag}`
  if (value.html_url !== notesUrl) return null
  const hasReleaseAssets = ASSETS.every((name) => assets.filter((item) => record(item) && item.name === name).length === 1 &&
    assets.some((item) => record(item) && item.name === name && item.state === 'uploaded' &&
      typeof item.size === 'number' && Number.isSafeInteger(item.size) && item.size > 0 &&
      item.browser_download_url === `${RELEASE_HOME}/download/${tag}/${name}`))
  return hasReleaseAssets ? { tag, notesUrl } : null
}

export class UpdateCheckError extends Error {
  readonly reason: 'missing' | 'limited' | 'invalid' | 'network'

  constructor(reason: UpdateCheckError['reason']) {
    super(reason)
    this.reason = reason
  }
}

async function readReleaseMetadata(response: Response): Promise<unknown> {
  const reportedSize = Number(response.headers.get('Content-Length'))
  if (reportedSize > MAX_METADATA_BYTES) {
    void response.body?.cancel().catch(() => {})
    throw new UpdateCheckError('invalid')
  }
  const reader = response.body?.getReader()
  if (!reader) throw new UpdateCheckError('invalid')
  const decoder = new TextDecoder('utf-8', { fatal: true })
  let text = ''
  let total = 0
  try {
    while (true) {
      const chunk = await reader.read()
      if (chunk.done) break
      total += chunk.value.byteLength
      if (total > MAX_METADATA_BYTES) throw new UpdateCheckError('invalid')
      try { text += decoder.decode(chunk.value, { stream: true }) }
      catch { throw new UpdateCheckError('invalid') }
    }
    try { return JSON.parse(text + decoder.decode()) }
    catch { throw new UpdateCheckError('invalid') }
  } finally {
    void reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

/** Set a firm connection limit and suppress credentials, referrers and redirects. Only called from a user action. */
export async function checkStableRelease(signal: AbortSignal, request: typeof fetch = fetch): Promise<StableRelease> {
  const controller = new AbortController()
  const abort = () => controller.abort()
  if (signal.aborted) abort()
  else signal.addEventListener('abort', abort, { once: true })
  const timeout = setTimeout(abort, 8000)
  try {
    const response = await request(RELEASE_API, {
      headers: { Accept: 'application/vnd.github+json' },
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      redirect: 'error',
      signal: controller.signal,
    })
    if (response.status === 404) throw new UpdateCheckError('missing')
    if (response.status === 403 || response.status === 429) throw new UpdateCheckError('limited')
    if (!response.ok) throw new UpdateCheckError('network')
    const release = parseStableRelease(await readReleaseMetadata(response))
    if (!release) throw new UpdateCheckError('invalid')
    return release
  } catch (error) {
    if (error instanceof UpdateCheckError) throw error
    if (error instanceof SyntaxError) throw new UpdateCheckError('invalid')
    throw new UpdateCheckError('network')
  } finally {
    clearTimeout(timeout)
    signal.removeEventListener('abort', abort)
  }
}
