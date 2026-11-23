import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle, ArrowLeft, Check, Copy, Download, Film, Image as ImageIcon, Loader2, Megaphone, Mic, RefreshCw, Scissors, Trash2, Undo2, Wand2 } from 'lucide-react'
import { getJSON, runTask, streamUrl } from '../../lib/api'
import { fmtDuration, sendFeedback } from '../../lib/auto'
import type { AutoChange, AutoCut, AutoFlag, AutoReport } from '../../lib/auto'
import { toast } from '../../lib/toast'
import type { Caption, PictureOverlay } from '../../types'
import { Badge, Bar } from '../AI/aiUi'
import { Empty, PanelShell, Section } from '../ui'
import { findWord, foldWord } from '../../lib/captions'

interface Props {
  jobId: string | null
  captions: Caption[]
  onUpdateCaptions: (updater: (prev: Caption[]) => Caption[]) => void
  overlays: PictureOverlay[]
  onUpdateOverlay: (id: string, patch: Partial<PictureOverlay>) => void
  onRemoveOverlay: (id: string) => void
  onSeek: (t: number) => void
  /** Jump to a second of the source file (the report's cuts are in those seconds; the player is on the timeline). */
  onSeekSource: (t: number) => void
  /** Cut a stretch of the source file out of the timeline; false when it is not there any more. */
  onCutSource: (start: number, end: number) => boolean
  /** Put a stretch the editor cut back into the timeline; false when it cannot be done automatically. */
  onRestoreSource: (start: number, end: number) => boolean
  onRender: () => void
  isRendering: boolean
  finalVideo: { url: string; name: string } | null
  onBack: () => void
}

const stripPunct = (s: string) => s.replace(/[.,،؛:!؟?«»"'()[\]…-]/g, '').replace(/‌/g, '')
const resolvedKey = (job: string) => `vse:auto-resolved:${job}`

const CUT_NAMES: Record<string, string> = { retake: 'first take', restart: 'restart', stutter: 'stutter', filler: 'thinking sound', stretch: 'drawn-out sound', pause: 'pause' }
const copy = (text: string, what: string) => void navigator.clipboard?.writeText(text).then(() => toast.success(`${what} copied`), () => toast.error('Could not copy'))

export const ReviewPanel: React.FC<Props> = ({ jobId, captions, onUpdateCaptions, overlays, onUpdateOverlay, onRemoveOverlay, onSeek, onSeekSource, onCutSource, onRestoreSource, onRender, isRendering, finalVideo, onBack }) => {
  const [restored, setRestored] = useState<Set<string>>(new Set())
  const [report, setReport] = useState<AutoReport | null>(null)
  const [error, setError] = useState('')
  const [resolved, setResolved] = useState<Set<string>>(new Set())
  const [busyPic, setBusyPic] = useState<Record<string, number>>({})
  const [prompts, setPrompts] = useState<Record<string, string>>({})

  useEffect(() => {
    setReport(null)
    setError('')
    if (!jobId) return
    getJSON<AutoReport>(`/api/auto/jobs/${jobId}/report`).then(setReport).catch((e) => setError(e instanceof Error ? e.message : 'No report'))
    try {
      setResolved(new Set(JSON.parse(localStorage.getItem(resolvedKey(jobId)) || '[]')))
    } catch {
      setResolved(new Set())
    }
  }, [jobId])

  const markResolved = useCallback(
    (key: string) => {
      setResolved((prev) => {
        const next = new Set(prev).add(key)
        if (jobId) {
          try {
            localStorage.setItem(resolvedKey(jobId), JSON.stringify([...next]))
          } catch {
            /* non-fatal */
          }
        }
        return next
      })
    },
    [jobId],
  )

  const flagKey = (f: AutoFlag) => `${f.kind}:${f.id}:${f.t ?? ''}`
  const open = useMemo(() => (report?.flags || []).filter((f) => !resolved.has(flagKey(f))), [report, resolved])

  /**
   * Put `text` in place of a word. `from` is what the word said when the report was made and `index` its place among the words;
   * the word is found by its spelling (see findWord), since the times in the report can be out of step with the timeline.
   */
  const replaceWord = (t: number, text: string, from?: string, index?: number) => {
    const hit = findWord(captions, t, from ? [from, text] : [text], index)
    if (!hit || (from && !hit.matched)) {
      toast.info(from ? `Could not find “${stripPunct(from)}” in the subtitles. It may have been cut or retyped.` : 'Could not find that word on the timeline any more')
      return false
    }
    const word = captions[hit.ci].words[hit.wi]
    if (foldWord(word.text) === foldWord(text)) {
      toast.info(`That word already reads “${stripPunct(text)}”`)
      return true
    }
    const tail = (word.text.match(/[.,،؛:!؟?…]+$/) || [''])[0]
    onUpdateCaptions((prev) =>
      prev.map((c, ci) => {
        if (ci !== hit.ci) return c
        const words = c.words.map((w, wi) => (wi === hit.wi ? { ...w, text: text + tail } : w))
        return { ...c, words, text: words.map((w) => w.text).join(' ') }
      }),
    )
    return true
  }

  const remake = async (slot: string, prompt?: string) => {
    if (!jobId) return
    setBusyPic((b) => ({ ...b, [slot]: 1 }))
    try {
      const done = await runTask(`/api/auto/jobs/${jobId}/picture`, { slot_id: slot, prompt }, (p) => setBusyPic((b) => ({ ...b, [slot]: Math.max(1, p.percent || 1) })))
      const overlay = (done as unknown as { result: { overlay: PictureOverlay } }).result.overlay
      onUpdateOverlay(slot, { path: overlay.path, url: overlay.url, name: overlay.name, ai: overlay.ai })
      void sendFeedback(jobId, slot, 'image', 'regenerated', prompt)
      toast.success('New picture ready')
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not remake the picture')
    } finally {
      setBusyPic((b) => {
        const rest = { ...b }
        delete rest[slot]
        return rest
      })
    }
  }

  const aiOverlays = overlays.filter((o) => o.ai && !o.ai.stamp_of)
  // The cuts that remove something said (a pause is not worth listing one by one).
  const spokenCuts: AutoCut[] = (report?.tighten?.items || []).filter((c) => c.kind === 'retake' || c.kind === 'restart' || c.kind === 'stutter' || c.kind === 'filler')
  const kit = report?.kit
  const changes: AutoChange[] = report?.transcript?.changes || []

  if (!jobId) {
    return (
      <PanelShell>
        <Empty>Run Auto Edit first. Its result opens here so you can check every picture and every doubtful word, then fix what is left by hand in the other tabs.</Empty>
        <button onClick={onBack} className="mt-3 flex items-center gap-2 px-3 py-2 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-xs font-bold"><Wand2 className="w-4 h-4" /> Go to Auto Edit</button>
      </PanelShell>
    )
  }

  return (
    <PanelShell>
      <div className="flex items-center gap-2">
        <button onClick={onBack} className="p-1.5 rounded-md border border-ink-700 text-ink-300 hover:bg-white/5" aria-label="Back to Auto Edit" title="Back to Auto Edit"><ArrowLeft className="w-3.5 h-3.5" /></button>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-bold text-white">Review</div>
          <div className="text-[11px] text-ink-500 truncate">{report ? `${open.length} to check · ${report.brain || 'AI model'}` : 'Loading…'}</div>
        </div>
        <button onClick={onRender} disabled={isRendering} className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-bold disabled:opacity-50" title="Render the video again with your changes: pictures, zooms, music and subtitles in one pass">
          {isRendering ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />} Render
        </button>
      </div>
      {error && <div className="mt-2 text-[11px] text-rose-300">{error}</div>}
      {finalVideo && (
        <div className="mt-3 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-2">
          <video key={finalVideo.url} className="w-full max-h-64 rounded-lg bg-black" controls preload="metadata" src={finalVideo.url} />
          <a className="mt-2 inline-flex items-center gap-1.5 text-[11px] text-emerald-300 hover:text-white" href={finalVideo.url} download={finalVideo.name}><Download className="w-3.5 h-3.5" /> {finalVideo.name}</a>
        </div>
      )}

      <Section icon={<AlertTriangle className="w-4 h-4" />} title="To check" accent="text-amber-400" right={<Badge tone={open.length ? 'amber' : 'emerald'}>{open.length ? `${open.length} open` : 'all clear'}</Badge>}>
        {open.length === 0 && <Empty>Nothing left the AI was unsure about. Watch the video once to be sure.</Empty>}
        <ul className="mt-2 space-y-2">
          {open.map((f) => {
            const key = flagKey(f)
            const slot = f.kind === 'image' ? overlays.find((o) => o.id === f.id) : undefined
            return (
              <li key={key} className="rounded-xl border border-ink-800 bg-ink-900/50 p-2.5" data-testid={`flag-${f.kind}`}>
                <div className="flex items-start gap-2">
                  <span className="mt-0.5 shrink-0 text-ink-400">{f.kind === 'subtitle' ? <Mic className="w-3.5 h-3.5" /> : f.kind === 'image' ? <ImageIcon className="w-3.5 h-3.5" /> : f.kind === 'retake' ? <Scissors className="w-3.5 h-3.5" /> : <Film className="w-3.5 h-3.5" />}</span>
                  <div className="min-w-0 flex-1">
                    <div className="text-xs text-white font-semibold break-words" dir="auto">{f.text}</div>
                    <div className="text-[10px] text-ink-500 leading-snug break-words">{f.reason}</div>
                  </div>
                  {typeof f.t === 'number' && <button onClick={() => (f.kind === 'retake' ? onSeekSource(Math.max(0, f.t! - 0.5)) : onSeek(Math.max(0, f.t! - 1)))} className="text-[10px] font-mono text-signal-300 hover:text-white shrink-0">{f.t.toFixed(1)}s</button>}
                </div>
                {f.kind === 'subtitle' && typeof f.t === 'number' && <SubtitleFix flag={f} onPick={(w) => {
                  if (replaceWord(f.t!, w, f.text, Number(f.id.replace(/^w/, '')))) {
                    markResolved(key)
                    if (jobId) void sendFeedback(jobId, f.id, 'subtitle', 'edited', `${f.text} → ${w}`)
                  }
                }} onKeep={() => { markResolved(key); if (jobId) void sendFeedback(jobId, f.id, 'subtitle', 'accepted') }} />}
                {f.kind === 'image' && (
                  <PictureRow
                    overlay={slot}
                    busy={busyPic[f.id]}
                    prompt={prompts[f.id]}
                    onPrompt={(v) => setPrompts((p) => ({ ...p, [f.id]: v }))}
                    onRemake={(p) => void remake(f.id, p)}
                    onKeep={() => { markResolved(key); if (jobId) void sendFeedback(jobId, f.id, 'image', 'accepted') }}
                    onRemove={() => { onRemoveOverlay(f.id); markResolved(key); if (jobId) void sendFeedback(jobId, f.id, 'image', 'deleted') }}
                  />
                )}
                {f.kind === 'retake' && typeof f.t === 'number' && typeof f.end === 'number' && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    <button onClick={() => { if (onCutSource(f.t!, f.end!)) { markResolved(key); if (jobId) void sendFeedback(jobId, f.id, 'retake', 'cut', f.text) } }} className="flex items-center gap-1 px-2 py-1 rounded-md bg-signal-600 hover:bg-signal-500 text-white text-[10px] font-bold"><Scissors className="w-3 h-3" /> Cut the first take</button>
                    <button onClick={() => { markResolved(key); if (jobId) void sendFeedback(jobId, f.id, 'retake', 'accepted', f.text) }} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">Keep both</button>
                  </div>
                )}
                {f.kind !== 'subtitle' && f.kind !== 'image' && f.kind !== 'retake' && (
                  <div className="mt-2"><button onClick={() => markResolved(key)} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">Dismiss</button></div>
                )}
              </li>
            )
          })}
        </ul>
      </Section>

      <Section icon={<ImageIcon className="w-4 h-4" />} title={`Pictures (${aiOverlays.length})`} accent="text-emerald-400">
        {aiOverlays.length === 0 && <Empty>No AI pictures in this edit.</Empty>}
        <ul className="mt-2 space-y-2">
          {aiOverlays.map((o) => {
            const ai = o.ai!
            return (
              <li key={o.id} className="rounded-xl border border-ink-800 bg-ink-900/50 p-2">
                <PictureRow
                  overlay={o}
                  title={`${ai.concept}`}
                  score={ai.score}
                  busy={busyPic[o.id]}
                  prompt={prompts[o.id] ?? ai.prompt}
                  why={ai.why}
                  onPrompt={(v) => setPrompts((p) => ({ ...p, [o.id]: v }))}
                  onSeek={() => onSeek(Math.max(0, o.start - 0.5))}
                  onRemake={(p) => void remake(o.id, p)}
                  onRemove={() => { onRemoveOverlay(o.id); if (jobId) void sendFeedback(jobId, o.id, 'image', 'deleted') }}
                  showPrompt
                />
              </li>
            )
          })}
        </ul>
      </Section>

      {spokenCuts.length > 0 && (
        <Section icon={<Scissors className="w-4 h-4" />} title={`Cut out of the speech (${spokenCuts.length})`} accent="text-rose-400">
          <div className="mt-1 text-[10px] text-ink-500 leading-snug">Sentences said twice, restarts and thinking sounds the editor removed. Putting one back teaches it to cut less of that kind.</div>
          <ul className="mt-2 space-y-1">
            {spokenCuts.map((c) => {
              const key = `${c.kind}:${c.start}`
              return (
                <li key={key} className="flex items-start gap-2 text-xs rounded-lg bg-ink-900/50 border border-ink-800 px-2 py-1.5">
                  <button onClick={() => onSeekSource(Math.max(0, c.start - 1))} className="font-mono text-[10px] text-signal-300 hover:text-white shrink-0 mt-0.5" title="Jump to where it was">{c.start.toFixed(1)}s</button>
                  <span className="min-w-0 flex-1">
                    <span className="text-[10px] text-ink-500">{CUT_NAMES[c.kind] || c.kind} · {(c.end - c.start).toFixed(1)}s{typeof c.judged === 'number' ? ` · AI ${Math.round(c.judged * 100)}% sure` : ''}</span>
                    <span className="block text-ink-400 line-through break-words" dir="auto">{c.removed}</span>
                    {c.kept && <span className="block text-emerald-300 break-words" dir="auto">{c.kept}</span>}
                  </span>
                  {restored.has(key) ? <span className="text-[10px] text-emerald-400 shrink-0 mt-0.5">back in</span> : (
                    <button title="Put this back into the video" aria-label="Put this cut back" onClick={() => { if (onRestoreSource(c.start, c.end)) { setRestored((r) => new Set(r).add(key)); if (jobId) void sendFeedback(jobId, key, 'cut', 'restored', c.removed) } }} className="p-1 rounded text-ink-500 hover:text-white hover:bg-white/5 shrink-0"><Undo2 className="w-3 h-3" /></button>
                  )}
                </li>
              )
            })}
          </ul>
        </Section>
      )}

      {kit && (kit.titles.length > 0 || kit.thumbnail) && (
        <Section icon={<Megaphone className="w-4 h-4" />} title="To publish with" accent="text-sky-400">
          {kit.thumbnail && (
            <div className="mt-2 flex gap-2 items-start">
              <img src={streamUrl(kit.thumbnail.path)} alt="Thumbnail" className="w-24 rounded-lg border border-ink-800 bg-black" loading="lazy" />
              <div className="min-w-0 text-[10px] text-ink-500 leading-snug">
                <div className="text-xs text-ink-100 font-semibold" dir="auto">{kit.thumbnail_text}</div>
                Thumbnail from {kit.thumbnail.t.toFixed(1)}s{kit.thumbnail.presenter ? '' : ' (the presenter was not found in the frames tried)'}.
                <a className="mt-1 flex items-center gap-1 text-sky-300 hover:text-white" href={streamUrl(kit.thumbnail.path)} download><Download className="w-3 h-3" /> Download</a>
              </div>
            </div>
          )}
          <ul className="mt-2 space-y-1">
            {kit.titles.map((t) => (
              <li key={t} className="flex items-center gap-2 text-xs rounded-lg bg-ink-900/50 border border-ink-800 px-2 py-1">
                <span className="flex-1 min-w-0 text-ink-100 break-words" dir="auto">{t}</span>
                <button aria-label="Copy this title" onClick={() => copy(t, 'Title')} className="p-1 rounded text-ink-500 hover:text-white hover:bg-white/5 shrink-0"><Copy className="w-3 h-3" /></button>
              </li>
            ))}
          </ul>
          {kit.description && (
            <div className="mt-2 rounded-lg bg-ink-900/50 border border-ink-800 px-2 py-1.5">
              <div className="text-[11px] text-ink-300 whitespace-pre-wrap break-words" dir="auto">{kit.description}</div>
              <button onClick={() => copy(kit.description, 'Description')} className="mt-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">Copy the description</button>
            </div>
          )}
          {kit.tags.length > 0 && (
            <div className="mt-2 flex flex-wrap items-center gap-1">
              {kit.tags.map((t) => <span key={t} className="px-1.5 py-0.5 rounded bg-ink-800 text-[10px] text-ink-300" dir="auto">{t}</span>)}
              <button onClick={() => copy(kit.tags.join('، '), 'Tags')} className="px-2 py-0.5 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">Copy</button>
            </div>
          )}
        </Section>
      )}

      {report?.chapters && report.chapters.items.length > 0 && (
        <Section icon={<Film className="w-4 h-4" />} title={`Chapters (${report.chapters.items.length})`} accent="text-amber-400">
          <ul className="mt-2 space-y-1">
            {report.chapters.items.map((c) => (
              <li key={c.t} className="flex items-center gap-2 text-xs rounded-lg bg-ink-900/50 border border-ink-800 px-2 py-1">
                <button onClick={() => onSeek(c.t)} className="font-mono text-[10px] text-signal-300 hover:text-white shrink-0" title="Jump here in the player">{Math.floor(c.t / 60)}:{String(Math.floor(c.t % 60)).padStart(2, '0')}</button>
                <span className="text-ink-100" dir="auto">{c.title}</span>
              </li>
            ))}
          </ul>
          <button onClick={() => { void navigator.clipboard?.writeText(report.chapters!.text).then(() => toast.success('Chapters copied'), () => toast.error('Could not copy')) }} className="mt-2 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">Copy the list for the description</button>
        </Section>
      )}

      <Section icon={<Mic className="w-4 h-4" />} title={`What the AI changed in the subtitles (${changes.length})`} accent="text-violet-400">
        {changes.length === 0 && <Empty>No words were changed.</Empty>}
        <ul className="mt-2 space-y-1">
          {changes.map((c) => (
            <li key={`${c.word}-${c.t}`} className="flex items-center gap-2 text-xs rounded-lg bg-ink-900/50 border border-ink-800 px-2 py-1">
              <button onClick={() => onSeek(Math.max(0, c.t - 1))} className="font-mono text-[10px] text-signal-300 hover:text-white shrink-0">{c.t.toFixed(1)}s</button>
              <span className="text-ink-500 line-through" dir="auto">{c.before}</span>
              <span className="text-emerald-300 font-semibold" dir="auto">{c.after}</span>
              <span className="ml-auto flex items-center gap-1 shrink-0">
                <span className="text-[10px] text-ink-500" title={`heard by ${c.heard_by.join(', ')}`}>{Math.round(c.p * 100)}%</span>
                <button title="Put the original word back" aria-label="Undo this change" onClick={() => { if (replaceWord(c.t, stripPunct(c.before), c.after, c.word)) { if (jobId) void sendFeedback(jobId, `w${c.word}`, 'subtitle', 'undone', `${c.before} ← ${c.after}`) } }} className="p-1 rounded text-ink-500 hover:text-white hover:bg-white/5"><Undo2 className="w-3 h-3" /></button>
              </span>
            </li>
          ))}
        </ul>
      </Section>

      {report && (
        <Section icon={<Check className="w-4 h-4" />} title="How it was checked" accent="text-sky-400">
          <ul className="mt-2 space-y-1 text-[11px] text-ink-400">
            {report.director && report.director.answered > 0 && (
              <li>
                {report.director.gloss?.lines ? `Gemma first read the ${report.director.gloss.lines} narration lines into English for the planner. ` : ''}
                The director thought through {report.director.steps.length} steps in {fmtDuration(report.director.seconds)}
                {report.director.summary ? `: ${report.director.summary.pictures} pictures averaging ${report.director.summary.mean_hold.toFixed(1)} s, ${report.director.summary.zooms} zooms, ${Math.round(report.director.summary.coverage * 100)}% of the video covered` : ''}.
                {report.director.summary && (report.director.summary.added_by_verifier || report.director.summary.changed_by_verifier || report.director.summary.dropped_by_verifier) ? ` The second editor (Gemma) checked every step: ${report.director.summary.added_by_verifier ?? 0} pictures added, ${report.director.summary.changed_by_verifier ?? 0} improved, ${report.director.summary.dropped_by_verifier ?? 0} dropped.` : ''}
                {report.director.review?.verdict ? ` Its second look: ${report.director.review.verdict}` : ''}
                {report.director.review?.applied.map((a) => ` ${a.id} ${a.action} (${a.why}).`).join('')}
                {report.director.taste_text ? ` Learned from your earlier reviews: ${report.director.taste_text}` : ''}
              </li>
            )}
            {report.framing && <li>Framing ({report.framing.style}): {report.framing.zoomed_shots} push-ins among {report.framing.shots} shots, {report.framing.hidden_switches} switches hidden behind a cut or picture, pushed in {Math.round(report.framing.zoom_share * 100)}% of the time, no shot longer than {report.framing.longest_shot.toFixed(0)} s{report.framing.face ? ', zooming toward the presenter\'s face' : ''}.</li>}
            {report.watch && !report.watch.error && <li>Watched by {report.watch.model}: {report.watch.events.length === 0 ? 'nothing but presenting was seen' : report.watch.events.map((e) => `${e.labels.join(', ')} at ${e.start.toFixed(0)}-${e.end.toFixed(0)} s`).join('; ')}{report.watch.proposed > report.watch.events.length ? ` (${report.watch.proposed - report.watch.events.length} more suggested, not confirmed by movement)` : ''}.{report.watch.decisions?.length ? ' ' + report.watch.decisions.join(' ') : ''}</li>}
            {report.tighten && <li>Tightened: {report.tighten.dead_air} pause{report.tighten.dead_air === 1 ? '' : 's'}, {report.tighten.fillers} thinking sound{report.tighten.fillers === 1 ? '' : 's'}, {report.tighten.stretches} drawn-out sound{report.tighten.stretches === 1 ? '' : 's'}, {report.tighten.hiccups} hiccup{report.tighten.hiccups === 1 ? '' : 's'} and {report.tighten.retakes ?? 0} first take{report.tighten.retakes === 1 ? '' : 's'} of a sentence said twice cut, {report.tighten.seconds.toFixed(1)} s in all{report.tighten.ear ? ' (the filled-pause model listened too)' : ''}{report.tighten.judged?.asked ? `; the AI model settled ${report.tighten.judged.asked} doubtful ones` : ''}.</li>}
            {report.director?.understand && report.director.understand.marked > 0 && <li>Before planning, Gemma marked {report.director.understand.marked} lines with something to show{report.director.summary?.negated ? `; ${report.director.summary.negated} picture${report.director.summary.negated === 1 ? ' is' : 's are'} crossed out because the narrator says not to` : ''}{report.director.summary && (report.director.summary.early || report.director.summary.late) ? `; ${report.director.summary.early ?? 0} arrive early and ${report.director.summary.late ?? 0} after their word` : ''}.</li>}
            {report.sfx && report.sfx.count > 0 && <li>Sound effects: {Object.entries(report.sfx.kinds).map(([k, n]) => `${n} ${k}${n === 1 ? '' : 's'}`).join(', ')} on one track you can turn down or mute.</li>}
            {report.memory && report.memory.videos > 0 && <li>From its memory of {report.memory.videos} earlier video{report.memory.videos === 1 ? '' : 's'}: pauses over {report.memory.tighten.min_gap}s cut, {Math.round(report.memory.emphasis_density * 100)}% of subtitles highlighted{report.memory.lessons.length ? `; lessons: ${report.memory.lessons.join(' ')}` : ''}.</li>}
            {report.cache && Object.values(report.cache).some((v) => v !== 'made') && <li>Reused from an earlier run of this video: {Object.entries(report.cache).filter(([, v]) => v !== 'made').map(([k, v]) => (v === 'reused' ? k : `${k} (${v})`)).join(', ')}.</li>}
            {report.audio?.focus?.ok && <li>Other voices: separated in {report.audio.focus.separated} of {report.audio.focus.windows} stretches{report.audio.focus.silenced ? `; where only others talked the sound is ${Math.abs(Math.round(report.audio.focus.others_db ?? 0))} dB quieter` : ''} ({report.audio.focus.enrolled ? 'your saved voice' : 'the loudest voice'} was kept).</li>}
            {report.audio && <li>Sound: {report.audio.verdict.ok ? `pauses ${Math.round(report.audio.verdict.noise_drop_db ?? 0)} dB quieter, voice level unchanged` : 'noise removal reduced or skipped'} ({report.audio.engine}).</li>}
            {report.transcript && <li>Subtitles heard by {report.transcript.sources.join(', ')}; {report.transcript.stats.contested} contested words, {report.transcript.stats.changed} changed, {report.transcript.stats.unsure} left for you.</li>}
            {report.decisions && <li>{report.decisions.total} typed AI decisions, {report.decisions.unsure} of them unsure.</li>}
            {report.render_check && <li>Finished video: {report.render_check.frames_checked} frames looked at, {report.render_check.issues.length} problems.</li>}
            {(report.plan_issues || []).map((i, k) => <li key={k} className="text-amber-300">{i.text}</li>)}
            {report.notes.map((n, k) => <li key={`n${k}`} className="text-amber-300">{n}</li>)}
          </ul>
        </Section>
      )}
    </PanelShell>
  )
}

const SubtitleFix: React.FC<{ flag: AutoFlag; onPick: (word: string) => void; onKeep: () => void }> = ({ flag, onPick, onKeep }) => {
  const options = (flag.reason.split('options: ')[1] || '').split(', ').filter((o) => o && stripPunct(o) !== stripPunct(flag.text))
  const [custom, setCustom] = useState('')
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5">
      {options.map((o) => <button key={o} onClick={() => onPick(o)} dir="auto" className="px-2 py-1 rounded-md bg-emerald-600/80 hover:bg-emerald-500 text-white text-[11px] font-semibold">{o}</button>)}
      <input value={custom} onChange={(e) => setCustom(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && custom.trim()) onPick(custom.trim()) }} dir="auto" placeholder="type the right word" aria-label="Type the correct word" className="flex-1 min-w-[96px] bg-ink-950 border border-ink-700 rounded-md px-2 py-1 text-[11px] text-ink-100 focus:border-signal-500 focus:outline-none" />
      {custom.trim() && <button onClick={() => onPick(custom.trim())} className="px-2 py-1 rounded-md bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-bold">Use</button>}
      <button onClick={onKeep} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200">It is right</button>
    </div>
  )
}

const PictureRow: React.FC<{
  overlay?: PictureOverlay
  title?: string
  score?: number
  busy?: number
  prompt?: string
  why?: string
  showPrompt?: boolean
  onPrompt: (v: string) => void
  onSeek?: () => void
  onRemake: (prompt?: string) => void
  onKeep?: () => void
  onRemove: () => void
}> = ({ overlay, title, score, busy, prompt, why, showPrompt, onPrompt, onSeek, onRemake, onKeep, onRemove }) => {
  const [edit, setEdit] = useState(false)
  if (!overlay) return <div className="mt-2 text-[10px] text-ink-500">This picture is not on the timeline any more.</div>
  return (
    <div className="mt-2 flex gap-2">
      <button onClick={onSeek} className="shrink-0 w-14 h-24 rounded-lg overflow-hidden bg-black border border-ink-800 relative" title="Show this picture in the player">
        <img src={streamUrl(overlay.path)} alt={title || overlay.name} className="w-full h-full object-cover" loading="lazy" />
        {busy !== undefined && <span className="absolute inset-0 bg-black/60 flex items-center justify-center"><Loader2 className="w-4 h-4 animate-spin text-white" /></span>}
      </button>
      <div className="min-w-0 flex-1">
        {title && <div className="text-xs text-white font-semibold truncate">{title}</div>}
        <div className="text-[10px] text-ink-500 font-mono">{overlay.start.toFixed(1)}–{overlay.end.toFixed(1)}s · {(overlay.end - overlay.start).toFixed(1)}s{overlay.ai?.layout ? ` · ${overlay.ai.layout === 'card' ? 'card' : 'full screen'}` : ''}</div>
        {why && <div className="text-[10px] text-ink-400 mt-0.5 leading-snug">{why}</div>}
        {typeof score === 'number' && <div className="mt-1"><Bar percent={score * 100} tone={score >= 0.65 ? 'bg-emerald-500' : 'bg-amber-500'} /><div className="text-[10px] text-ink-500 mt-0.5">AI score {Math.round(score * 100)}%</div></div>}
        {busy !== undefined && <div className="mt-1"><Bar percent={busy} tone="bg-sky-500" /></div>}
        <div className="mt-1.5 flex flex-wrap gap-1.5">
          <button disabled={busy !== undefined} onClick={() => onRemake(edit ? prompt : undefined)} className="flex items-center gap-1 px-2 py-1 rounded-md bg-signal-600 hover:bg-signal-500 text-white text-[10px] font-bold disabled:opacity-50"><RefreshCw className="w-3 h-3" /> Remake</button>
          {showPrompt && <button onClick={() => setEdit((v) => !v)} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">{edit ? 'Hide prompt' : 'Edit prompt'}</button>}
          {onKeep && <button onClick={onKeep} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">Keep it</button>}
          <button onClick={onRemove} className="flex items-center gap-1 px-2 py-1 rounded-md bg-rose-500/15 hover:bg-rose-500/25 text-[10px] text-rose-200"><Trash2 className="w-3 h-3" /> Remove</button>
        </div>
        {showPrompt && edit && <textarea value={prompt || ''} onChange={(e) => onPrompt(e.target.value)} rows={4} spellCheck={false} aria-label="Picture prompt" className="mt-1.5 w-full bg-ink-950 border border-ink-700 rounded-md px-2 py-1 text-[10px] text-ink-100 focus:border-signal-500 focus:outline-none" />}
      </div>
    </div>
  )
}
