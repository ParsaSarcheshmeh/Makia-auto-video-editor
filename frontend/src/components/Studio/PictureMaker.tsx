import React, { useMemo, useState } from 'react'
import { Download, ImagePlus, Loader2, Plus, Sparkles, Wand2 } from 'lucide-react'
import { assetDrag, downloadFile, fileNameFor } from '../../lib/assets'
import { runTask } from '../../lib/api'
import { captionAt } from '../../lib/captions'
import { mediaUrl } from '../../lib/ai'
import { useManualTask } from '../../lib/manual'
import type { PictureResult, PictureVariant } from '../../lib/manual'
import { toast } from '../../lib/toast'
import { Badge, inputCls } from '../AI/aiUi'
import { btn } from '../ui'
import { PLACEMENTS, aspectFor, placementFields, span } from './pictureActions'
import type { Placement } from './pictureActions'
import type { StudioCtx } from './types'
import { Block, Seg, TaskLine, scoreTone } from './ui'

const STYLE_LABELS: Record<string, string> = { auto: 'Auto', photo: 'Photo', illustration: 'Illustration', '3d': '3D', flat: 'Flat', watercolor: 'Watercolor', cinematic: 'Cinematic' }
const EXAMPLES = ['a glass of saffron tea on a wooden table', 'یک سیب قرمز روی میز چوبی', 'a stomach drawn as a clean medical illustration', 'bright green leaves in morning light']
export const SECONDS = [3, 4, 5, 6, 8]

/** Put a painted variant on the video: sharpen it to the frame size, then add it as a picture layer. */
export async function addVariant(ctx: StudioCtx, v: PictureVariant, description: string, placement: Placement, seconds: number, flavor: string, at?: number): Promise<string | null> {
  let path = v.path
  let w = v.width
  let h = v.height
  try {
    const done = (await runTask('/api/manual/picture/sharpen', { path: v.path, frame_width: Math.round(ctx.frame.w), flavor })) as unknown as { result: { path: string } }
    path = done.result.path
    h = Math.round((ctx.frame.w * v.height) / Math.max(1, v.width))
    w = Math.round(ctx.frame.w)
  } catch (e) {
    toast.info(`Added without sharpening: ${e instanceof Error ? e.message : e}`)
  }
  const when = span(at ?? ctx.currentTime, seconds, ctx.duration)
  const fields = placementFields(placement, ctx.frame, w, h)
  const id = ctx.addPicture({
    kind: 'image', path, url: mediaUrl(path), name: `AI picture · ${description.slice(0, 40)}`, ...fields, opacity: 1, start: when.start, end: when.end, fadeIn: 0.35, fadeOut: 0.35,
    ai: { concept: description, prompt: v.prompt, score: v.score, flagged: !v.passed && v.judged, sentence: captionAt(ctx.captions, ctx.currentTime)?.text ?? '' },
  })
  ctx.select({ kind: 'overlay', id })
  return id
}

/** Describe a picture in words; the AI paints a few, checks them, and the good one goes on the video. */
export const PictureMaker: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [description, setDescription] = useState('')
  const [style, setStyle] = useState('auto')
  const [count, setCount] = useState(2)
  const [check, setCheck] = useState(true)
  const [useNarration, setUseNarration] = useState(true)
  const [placement, setPlacement] = useState<Placement>('cutaway')
  const [seconds, setSeconds] = useState(4)
  const [adding, setAdding] = useState<string | null>(null)
  const task = useManualTask<PictureResult>()
  const narration = useMemo(() => captionAt(ctx.captions, ctx.currentTime)?.text ?? '', [ctx.captions, ctx.currentTime])

  const make = async () => {
    if (!description.trim()) return
    const res = await task.run('/api/manual/picture', {
      description, context: useNarration ? narration : '', aspect: aspectFor(ctx.frame), count, style, check, improve: true, language: ctx.language,
    })
    if (res) ctx.setBatches((b) => [{ id: `b_${Date.now().toString(36)}`, description, result: res }, ...b].slice(0, 6))
  }

  const add = async (v: PictureVariant, desc: string) => {
    setAdding(v.path)
    try {
      await addVariant(ctx, v, desc, placement, seconds, style)
      toast.success('Picture added. Drag it on the video, or change it on the right.')
    } finally {
      setAdding(null)
    }
  }

  return (
    <Block icon={<ImagePlus className="w-4 h-4" />} title="AI picture" hint="Describe it; the AI paints, checks and repaints bad ones">
      {useNarration && narration && (
        <p dir="auto" className="text-[10px] text-ink-500 leading-snug border-l-2 border-ink-700 pl-2" title="The picture is made to suit this line">
          Narrator now: «{narration.length > 90 ? `${narration.slice(0, 90)}…` : narration}»
        </p>
      )}
      <textarea
        className={`${inputCls} h-20 resize-none`}
        dir="auto"
        value={description}
        onChange={(e) => setDescription(e.target.value)}
        onKeyDown={(e) => {
          if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') void make()
        }}
        placeholder="What should the picture show? Any language."
        maxLength={600}
      />
      {!description && (
        <div className="flex flex-wrap gap-1">
          {EXAMPLES.map((x) => (
            <button key={x} onClick={() => setDescription(x)} dir="auto" className="px-2 py-0.5 rounded-full bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-300 truncate max-w-full">
              {x}
            </button>
          ))}
        </div>
      )}
      <div className="space-y-1.5">
        <Seg value={style} onChange={setStyle} options={Object.keys(STYLE_LABELS).map((id) => ({ id, label: STYLE_LABELS[id] }))} />
        <div className="flex items-center gap-3 text-[11px] text-ink-400">
          <span>Make</span>
          <Seg value={String(count)} onChange={(v) => setCount(Number(v))} options={[1, 2, 3, 4].map((n) => ({ id: String(n), label: String(n) }))} />
          <label className="flex items-center gap-1.5 cursor-pointer ml-auto" title="The AI looks at each picture, and paints again from a better prompt when it is bad">
            <input type="checkbox" className="accent-signal-500" checked={check} onChange={(e) => setCheck(e.target.checked)} /> AI checks them
          </label>
        </div>
        <label className="flex items-center gap-1.5 text-[11px] text-ink-400 cursor-pointer">
          <input type="checkbox" className="accent-signal-500" checked={useNarration} onChange={(e) => setUseNarration(e.target.checked)} /> Suit what the narrator says now
        </label>
      </div>
      <button onClick={() => void make()} disabled={!description.trim() || task.running || !ctx.videoPath} className={`${btn.primary} w-full py-2 text-xs flex items-center justify-center gap-1.5`}>
        {task.running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
        {task.running ? 'Painting…' : `Make ${count === 1 ? 'a picture' : `${count} pictures`}`}
      </button>
      <TaskLine task={task} onDismiss={task.clearError} />

      <div className="rounded-lg bg-ink-925 border border-ink-800 p-2 space-y-1.5">
        <div className="eyebrow">When I add one</div>
        <Seg value={placement} onChange={(v) => setPlacement(v as Placement)} options={PLACEMENTS.map((p) => ({ id: p.id, label: p.label, title: p.hint }))} />
        <div className="flex items-center gap-1.5 text-[11px] text-ink-400">
          <span>Show for</span>
          <Seg value={String(seconds)} onChange={(v) => setSeconds(Number(v))} options={SECONDS.map((s) => ({ id: String(s), label: `${s}s` }))} />
        </div>
        <p className="text-[10px] text-ink-500">Starts at the playhead ({ctx.currentTime.toFixed(1)}s). Move or stretch it on the timeline afterwards.</p>
      </div>

      {ctx.batches.map((b) => (
        <div key={b.id} className="space-y-1.5">
          <div className="flex items-center gap-1.5">
            <span dir="auto" className="flex-1 min-w-0 truncate text-[11px] text-ink-300 font-semibold">
              {b.description}
            </span>
            <button onClick={() => setDescription(b.description)} className="text-[10px] text-ink-500 hover:text-white" title="Use this description again">
              reuse
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {b.result.variants.map((v) => (
              <figure key={v.path} className="rounded-lg overflow-hidden border border-ink-800 bg-black/40 relative group cursor-grab" title="Drag onto the timeline, or press Add to video" {...assetDrag({ type: 'image', path: v.path, url: v.url, name: b.description.slice(0, 40), width: v.width, height: v.height, prompt: v.prompt, score: v.score, sharpen: true, style })}>
                <img src={v.url} alt={v.prompt} className="w-full aspect-[3/4] object-cover" loading="lazy" />
                <button onClick={() => downloadFile(v.url, fileNameFor(b.description, v.path))} className="absolute top-1 right-1 p-1 rounded bg-black/60 text-ink-200 hover:text-white opacity-0 group-hover:opacity-100 transition" aria-label="Download the picture" title="Download"><Download className="w-3.5 h-3.5" /></button>
                <div className="absolute top-1 left-1 flex gap-1">
                  {v.judged && <Badge tone={v.passed ? scoreTone(v.score) : 'rose'} title={v.failed.join('; ') || 'passed the AI check'}>{v.passed ? '✓' : '!'} {Math.round(v.score * 100)}</Badge>}
                  {v.attempt > 0 && <Badge tone="violet" title="Painted again from an improved prompt">redone</Badge>}
                </div>
                <button
                  onClick={() => void add(v, b.description)}
                  disabled={adding !== null}
                  className="absolute inset-x-1 bottom-1 py-1.5 rounded-md bg-signal-600/95 hover:bg-signal-500 text-white text-[11px] font-bold flex items-center justify-center gap-1 disabled:opacity-60"
                >
                  {adding === v.path ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />} Add to video
                </button>
                {v.failed.length > 0 && <figcaption className="absolute left-1 right-1 bottom-9 text-[9px] text-rose-200 bg-black/70 rounded px-1 py-0.5 truncate">{v.failed.join(' · ')}</figcaption>}
              </figure>
            ))}
          </div>
          <p className="text-[10px] text-ink-500 leading-snug flex gap-1">
            <Sparkles className="w-3 h-3 shrink-0 mt-0.5 text-signal-400" />
            <span dir="auto" className="break-words">{b.result.prompt}</span>
          </p>
        </div>
      ))}
    </Block>
  )
}
