import { useEffect, useId, useRef, useState } from 'react'
import { ArrowDownToLine, ExternalLink, RefreshCw } from 'lucide-react'
import { checkStableRelease, compareStableTags, stableTag, UpdateCheckError } from '../lib/updates'
import type { StableRelease } from '../lib/updates'

const buildTag = stableTag(import.meta.env.VITE_MAKIA_BUILD_TAG)
const previewBase = stableTag(import.meta.env.VITE_MAKIA_PREVIEW_BASE)
const errors: Record<UpdateCheckError['reason'], string> = {
  missing: 'No public stable release found.',
  limited: 'GitHub limited this check. Try again later.',
  invalid: 'GitHub did not return a complete stable installer release.',
  network: 'Could not reach GitHub. You can keep editing and try again.',
}

type Status = { kind: 'idle' } | { kind: 'checking' } | { kind: 'ready'; release: StableRelease } | { kind: 'error'; message: string }

function releaseStatus(release: StableRelease): string {
  const baseline = buildTag ?? previewBase
  if (!baseline) return `Latest stable release: ${release.tag}.`
  const order = compareStableTags(release.tag, baseline)
  if (order > 0) return `New stable release: ${release.tag}.`
  if (previewBase && !buildTag) return `Latest stable release: ${release.tag}.`
  return order === 0 ? `This build matches the latest stable version (${release.tag}).` :
    `This build (${baseline}) is newer than the latest public stable release (${release.tag}).`
}

/** Explicit, read-only desktop check. The editor never checks automatically or downloads an installer. */
export function UpdateCheck() {
  const id = useId()
  const box = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  const request = useRef<AbortController | null>(null)
  const [open, setOpen] = useState(false)
  const [status, setStatus] = useState<Status>({ kind: 'idle' })

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (!open) return
    const outside = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open])

  const check = async () => {
    if (request.current) return
    const controller = new AbortController()
    request.current = controller
    setStatus({ kind: 'checking' })
    try {
      const release = await checkStableRelease(controller.signal)
      if (!controller.signal.aborted) setStatus({ kind: 'ready', release })
    } catch (error) {
      if (!controller.signal.aborted) setStatus({ kind: 'error', message: errors[error instanceof UpdateCheckError ? error.reason : 'network'] })
    } finally {
      if (request.current === controller) request.current = null
    }
  }

  const baseline = buildTag ? `Build ${buildTag}` : previewBase ? `Preview based on ${previewBase}` : 'Source build · version unavailable'

  return (
    <div ref={box} className="relative" onKeyDown={(event) => {
      if (event.key !== 'Escape' || !open) return
      event.stopPropagation()
      setOpen(false)
      trigger.current?.focus()
    }} onBlur={(event) => {
      if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setOpen(false)
    }}>
      <button ref={trigger} type="button" title="Studio updates" aria-label="Studio updates"
        aria-expanded={open} aria-controls={open ? id : undefined}
        className="h-8 w-8 grid place-items-center rounded-md bg-ink-800 hover:bg-ink-750 text-ink-300"
        onClick={() => setOpen((value) => !value)}>
        <ArrowDownToLine size={15} aria-hidden="true" />
      </button>

      {open && (
        <section id={id} aria-label="Studio updates" className="desktop-look-popover glass modal-pop absolute right-0 top-full mt-2 w-64 rounded-xl p-3 z-50 whitespace-normal">
          <h2 className="text-sm text-ink-50">Studio updates</h2>
          <p className="text-xs text-ink-400 mt-1">{baseline}</p>
          <p className="text-xs text-ink-200 mt-2 min-h-8" role="status">
            {status.kind === 'idle' ? 'Checks GitHub for a stable release. Nothing downloads or installs.' :
              status.kind === 'checking' ? 'Checking GitHub…' :
              status.kind === 'ready' ? releaseStatus(status.release) : status.message}
          </p>
          <button type="button" onClick={() => void check()} aria-disabled={status.kind === 'checking'}
            className="mt-2 flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-ink-800 hover:bg-ink-750 text-ink-100 text-xs font-semibold">
            <RefreshCw size={13} aria-hidden="true" /> Check for updates
          </button>
          {status.kind === 'ready' && <a href={status.release.notesUrl} target="_blank" rel="noopener noreferrer"
            className="mt-2.5 w-fit flex items-center gap-1.5 text-signal-300 hover:underline text-xs">
            Release notes <ExternalLink size={12} aria-hidden="true" />
          </a>}
        </section>
      )}
    </div>
  )
}
