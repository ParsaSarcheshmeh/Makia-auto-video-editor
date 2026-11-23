import { useEffect, useMemo, useState } from 'react'
import type { Clip } from '../../types'

/**
 * Seek-friendly copies of the videos on the timeline, for the preview only.
 *
 * A phone video has a full picture every few seconds, and after a cut the browser must decode from the last one up to the
 * frame it jumps to: a pause at every cut. The server makes (once, in the background) a small copy with a full picture every
 * 8 frames; once it is ready the preview plays that copy and the jumps are instant. Exports never use it. A file that already
 * seeks fast, or a failed build, keeps the original, and nothing is asked when the timeline has no cut at all.
 */
export function usePreviewProxies(clips: Clip[]): Clip[] {
  const [urls, setUrls] = useState<Record<string, string>>({})
  const paths = useMemo(() => {
    const count = new Map<string, number>()
    for (const c of clips) if (c.kind === 'video' && c.path && !c.track) count.set(c.path, (count.get(c.path) ?? 0) + 1)
    return [...count.entries()].filter(([, n]) => n >= 2).map(([p]) => p).sort()
  }, [clips])
  const key = paths.join('|')

  useEffect(() => {
    let stopped = false
    let timer = 0
    const wanted = key ? key.split('|') : []
    const ask = async (path: string, attempt: number) => {
      try {
        const res = await fetch('/api/media/proxy', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }) })
        if (!res.ok || stopped) return
        const data = (await res.json()) as { state: string; url?: string }
        if (data.state === 'ready' && data.url) setUrls((u) => (u[path] === data.url ? u : { ...u, [path]: data.url as string }))
        else if (data.state === 'building' && attempt < 120) timer = window.setTimeout(() => void ask(path, attempt + 1), 2500)
      } catch {
        /* the original file keeps playing */
      }
    }
    for (const p of wanted) void ask(p, 0)
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [key])

  return useMemo(() => (Object.keys(urls).length ? clips.map((c) => (c.kind === 'video' && urls[c.path] ? { ...c, url: urls[c.path] } : c)) : clips), [clips, urls])
}
