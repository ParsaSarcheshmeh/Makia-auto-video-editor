import React, { useEffect, useState } from 'react'
import { ChevronDown, ChevronUp, Copy, Image as ImageIcon, Loader2, Trash2, Wand2 } from 'lucide-react'
import { runTask } from '../../lib/api'
import { clipLength, freeTrack, insertClip, overlayToClip } from '../../lib/clips'
import { mediaUrl } from '../../lib/ai'
import { useManualTask } from '../../lib/manual'
import type { PictureResult, PictureVariant } from '../../lib/manual'
import { toast } from '../../lib/toast'
import type { PictureOverlay } from '../../types'
import { Badge, inputCls } from '../AI/aiUi'
import { NumberField, Slider, btn } from '../ui'
import { PLACEMENTS, aspectFor, placementFields, placementOf, span } from './pictureActions'
import type { Placement } from './pictureActions'
import { SECONDS } from './PictureMaker'
import type { StudioCtx } from './types'
import { Block, Seg, TaskLine, scoreTone } from './ui'

/** The natural size of a picture, once it has loaded (placement is worked out from its shape). */
function useNaturalSize(url: string): { w: number; h: number } {
  const [size, setSize] = useState({ w: 1, h: 1 })
  useEffect(() => {
    let live = true
    const img = new Image()
    img.onload = () => live && setSize({ w: img.naturalWidth || 1, h: img.naturalHeight || 1 })
    img.src = url
    return () => {
      live = false
    }
  }, [url])
  return size
}

/** Edit a picture on the video: when and how it shows, and for AI pictures, what it shows. */
export const PictureInspector: React.FC<{ ctx: StudioCtx; o: PictureOverlay }> = ({ ctx, o }) => {
  const [prompt, setPrompt] = useState(o.ai?.prompt ?? '')
  const [count, setCount] = useState(2)
  const [options, setOptions] = useState<PictureVariant[]>([])
  const [swapping, setSwapping] = useState<string | null>(null)
  const task = useManualTask<PictureResult>()
  const size = useNaturalSize(o.url)
  const placement = placementOf(o, ctx.frame, size.w, size.h)
  const limit = ctx.duration
  const patch = (changes: Partial<PictureOverlay>, coalesce = false) => ctx.updateOverlay(o.id, changes, coalesce ? { coalesce: true } : undefined)

  useEffect(() => {
    setPrompt(o.ai?.prompt ?? '')
    setOptions([])
    // Another picture was picked: its own prompt, no leftover choices.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [o.id])

  const remake = async () => {
    if (!prompt.trim()) return
    const res = await task.run('/api/manual/picture', {
      description: prompt, context: o.ai?.sentence ?? '', aspect: aspectFor(ctx.frame), count, style: 'auto', check: true, improve: true, language: ctx.language,
    })
    if (res) setOptions(res.variants)
  }

  const swapIn = async (v: PictureVariant) => {
    setSwapping(v.path)
    let path = v.path
    let w = v.width
    let h = v.height
    try {
      const done = (await runTask('/api/manual/picture/sharpen', { path: v.path, frame_width: Math.round(ctx.frame.w), flavor: 'illustration' })) as unknown as { result: { path: string } }
      path = done.result.path
      w = Math.round(ctx.frame.w)
      h = Math.round((ctx.frame.w * v.height) / Math.max(1, v.width))
    } catch (e) {
      toast.info(`Used without sharpening: ${e instanceof Error ? e.message : e}`)
    }
    const refit = placement === 'custom' ? {} : placementFields(placement, ctx.frame, w, h)
    patch({ path, url: mediaUrl(path), ...refit, ai: { concept: o.ai?.concept ?? prompt, ...o.ai, prompt: v.prompt, score: v.score, flagged: v.judged && !v.passed } })
    setOptions([])
    setSwapping(null)
    toast.success('Picture replaced')
  }

  const lasts = o.end - o.start
  const place = (p: Placement) => patch(placementFields(p, ctx.frame, size.w, size.h))
  const duration = (secs: number) => {
    const s = span(o.start, secs, limit)
    patch({ start: s.start, end: s.end })
  }

  return (
    <div className="space-y-3">
      <Block
        icon={<ImageIcon className="w-4 h-4" />}
        title={o.ai ? 'AI picture' : o.kind === 'sticker' ? 'Sticker' : o.kind === 'video' ? 'Video on top' : 'Picture'}
        hint={o.name}
        right={o.ai?.score !== undefined ? <Badge tone={o.ai.flagged ? 'rose' : scoreTone(o.ai.score)} title="How well the AI check liked it">{o.ai.flagged ? '!' : '✓'} {Math.round(o.ai.score * 100)}</Badge> : undefined}
      >
        <div className="rounded-lg overflow-hidden bg-black/50 flex items-center justify-center max-h-56">
          {o.kind === 'video' ? <video src={o.url} muted className="max-h-56 w-full object-contain" /> : <img src={o.url} alt={o.name} className="max-h-56 w-full object-contain" />}
        </div>

        {o.ai && (
          <div className="space-y-2">
            <textarea className={`${inputCls} h-20 resize-none text-[11px]`} dir="auto" value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="What the picture shows" aria-label="What the picture shows" />
            <div className="flex items-center gap-2 text-[11px] text-ink-400">
              <span>Make</span>
              <Seg value={String(count)} onChange={(v) => setCount(Number(v))} options={[1, 2, 3].map((n) => ({ id: String(n), label: String(n) }))} />
              <span>new</span>
            </div>
            <button onClick={() => void remake()} disabled={!prompt.trim() || task.running} className={`${btn.primary} w-full py-2 text-xs flex items-center justify-center gap-1.5`}>
              {task.running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
              {task.running ? 'Painting…' : 'Paint it again'}
            </button>
            <TaskLine task={task} onDismiss={task.clearError} />
            {options.length > 0 && (
              <div className="grid grid-cols-2 gap-1.5">
                {options.map((v) => (
                  <button key={v.path} onClick={() => void swapIn(v)} disabled={swapping !== null} className="relative rounded-lg overflow-hidden border border-ink-800 hover:border-signal-400 group disabled:opacity-60" title="Use this one instead">
                    <img src={v.url} alt={v.prompt} className="w-full aspect-[3/4] object-cover" />
                    <span className="absolute top-1 left-1">{v.judged && <Badge tone={v.passed ? scoreTone(v.score) : 'rose'}>{v.passed ? '✓' : '!'} {Math.round(v.score * 100)}</Badge>}</span>
                    <span className="absolute inset-x-1 bottom-1 py-1 rounded bg-signal-600/90 text-white text-[10px] font-bold flex items-center justify-center gap-1">
                      {swapping === v.path ? <Loader2 className="w-3 h-3 animate-spin" /> : null} Use this
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </Block>

      <Block title="Where and how big">
        <Seg value={placement} onChange={(v) => v !== 'custom' && place(v as Placement)} options={[...PLACEMENTS.map((p) => ({ id: p.id, label: p.label, title: p.hint })), ...(placement === 'custom' ? [{ id: 'custom', label: 'Custom' }] : [])]} />
        <Slider label="Size" value={`${Math.round(o.scale)}%`} min={3} max={250} step={1} v={Math.min(250, o.scale)} onChange={(v) => patch({ scale: v }, true)} />
        <Slider label="Opacity" value={`${Math.round(o.opacity * 100)}%`} min={0.05} max={1} step={0.05} v={o.opacity} onChange={(v) => patch({ opacity: v }, true)} />
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Fade in" value={`${(o.fadeIn || 0).toFixed(1)}s`} min={0} max={2} step={0.05} v={o.fadeIn || 0} onChange={(v) => patch({ fadeIn: v }, true)} />
          <Slider label="Fade out" value={`${(o.fadeOut || 0).toFixed(1)}s`} min={0} max={2} step={0.05} v={o.fadeOut || 0} onChange={(v) => patch({ fadeOut: v }, true)} />
        </div>
        <p className="text-[10px] text-ink-500">Drag the picture on the video to move it; drag its corner dot to resize.</p>
      </Block>

      <Block title="When it shows" hint={`${lasts.toFixed(1)} seconds`}>
        <div className="grid grid-cols-2 gap-2">
          {(['start', 'end'] as const).map((field) => (
            <div key={field} className="space-y-1">
              <div className="text-[10px] text-ink-500 flex justify-between">
                <span>{field === 'start' ? 'From' : 'To'}</span>
                <button onClick={() => patch(field === 'start' ? { start: Math.min(ctx.currentTime, o.end - 0.2) } : { end: Math.max(ctx.currentTime, o.start + 0.2) })} className="text-signal-300 hover:text-white" title={`Set it to the playhead (${field === 'start' ? 'I' : 'O'})`}>
                  = playhead
                </button>
              </div>
              <NumberField value={field === 'start' ? o.start : o.end} min={0} max={limit > 0 ? limit : Number.POSITIVE_INFINITY} step={0.1} sibling={field === 'start' ? o.end : o.start} isStart={field === 'start'} onChange={(v) => patch({ [field]: v })} className="w-full bg-ink-950 border border-ink-700 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
            </div>
          ))}
        </div>
        <div className="flex items-center gap-1.5 text-[11px] text-ink-400">
          <span>Last</span>
          <Seg value={SECONDS.includes(Math.round(lasts)) && Math.abs(lasts - Math.round(lasts)) < 0.05 ? String(Math.round(lasts)) : ''} onChange={(v) => duration(Number(v))} options={SECONDS.map((s) => ({ id: String(s), label: `${s}s` }))} />
        </div>
        <button onClick={() => ctx.seek(o.start)} className={`${btn.soft} w-full py-1.5 text-[11px]`}>Jump to where it starts</button>
      </Block>

      <button
        onClick={() => {
          if (o.keyColor) return void toast.info('A picture with a green-screen key stays a picture layer')
          const clip = overlayToClip(o, ctx.frame, size)
          ctx.setClips((list) => insertClip(list, { ...clip, track: freeTrack(list, clip.start, clipLength(clip)) }, clip.start, false))
          ctx.removeOverlay(o.id)
          ctx.select({ kind: 'clip', id: clip.id })
        }}
        className={`${btn.soft} w-full py-1.5 text-[11px]`}
        title="Turns it into a clip on a video track above the main one, where it can have keyframes, a mask, a blend mode and a speed ramp"
      >
        Move to a video track (keyframes, mask, blend)
      </button>

      <div className="grid grid-cols-3 gap-1.5">
        <button onClick={() => ctx.duplicateOverlay(o.id)} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`}><Copy className="w-3.5 h-3.5" /> Copy</button>
        <div className="flex gap-1">
          <button onClick={() => ctx.reorderOverlay(o.id, 1)} className={`${btn.soft} flex-1 py-1.5 flex items-center justify-center`} title="Bring forward"><ChevronUp className="w-4 h-4" /></button>
          <button onClick={() => ctx.reorderOverlay(o.id, -1)} className={`${btn.soft} flex-1 py-1.5 flex items-center justify-center`} title="Send backward"><ChevronDown className="w-4 h-4" /></button>
        </div>
        <button onClick={() => { ctx.removeOverlay(o.id); ctx.select(null) }} className="py-1.5 rounded-lg text-[11px] text-rose-300 hover:bg-rose-500/15 border border-rose-500/20 flex items-center justify-center gap-1"><Trash2 className="w-3.5 h-3.5" /> Delete</button>
      </div>
    </div>
  )
}
