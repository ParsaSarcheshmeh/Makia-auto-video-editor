import React, { useEffect, useState } from 'react'
import { Loader2, Scissors, Split, UsersRound } from 'lucide-react'
import { getJSON } from '../../lib/api'
import { splitAt, mainClips } from '../../lib/clips'
import { changePoints, defaultSpeakers, paintSpeakers, soloRanges, splitBySpeaker } from '../../lib/speakers'
import type { SpeakerTurn } from '../../lib/speakers'
import type { TidyItem } from '../../lib/tidy'
import { toast } from '../../lib/toast'
import type { SpeakerInfo } from '../../types'
import { inputCls } from '../AI/aiUi'
import { Toggle, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block } from './ui'

const share = (turns: SpeakerTurn[], id: number) => turns.filter((t) => t.speaker === id).reduce((s, t) => s + (t.end - t.start), 0)

/**
 * Speakers: for a video with two or more people. Finds who talks when (Nemotron 3 Diarization, run on the processor), then colours the
 * subtitles per person, names them, splits subtitles where the speaker changes, cuts one person out, and cuts the picture where the
 * speaker changes (so each shot can be zoomed or framed on its own).
 */
export const SpeakersPanel: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [ready, setReady] = useState<boolean | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [colour, setColour] = useState(true)
  const [turns, setTurns] = useState<SpeakerTurn[]>([])
  const people = ctx.edit.speakers ?? []

  useEffect(() => {
    getJSON<{ ready: boolean }>('/api/manual/speakers/status').then((r) => setReady(r.ready)).catch(() => setReady(false))
  }, [])

  /** Run `job` with the fresh turns (the scan is kept by the backend, so this is quick after the first time). */
  const withTurns = async (label: string, job: (t: SpeakerTurn[]) => void) => {
    if (!ctx.videoPath) return
    setBusy(label)
    try {
      const res = await ctx.speakersScan()
      if (!res || res.turns.length === 0) {
        toast.info(res?.notes[0] ?? 'No one was heard speaking.')
        return
      }
      setTurns(res.turns)
      job(res.turns)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Could not find the speakers')
    } finally {
      setBusy(null)
    }
  }

  const peopleFor = (t: SpeakerTurn[]): SpeakerInfo[] => {
    const found = defaultSpeakers(t.map((x) => x.speaker))
    return found.map((p) => people.find((q) => q.id === p.id) ?? p)
  }

  const find = () =>
    void withTurns('find', (t) => {
      const next = peopleFor(t)
      ctx.patchEdit({ speakers: next })
      toast.success(next.length === 1 ? 'Only one person is talking' : `${next.length} people found`)
    })

  const splitSubtitles = () =>
    void withTurns('split', (t) => {
      const next = peopleFor(t)
      ctx.patchEdit({ speakers: next })
      const before = ctx.captions.length
      const split = splitBySpeaker(ctx.captions, t)
      ctx.setCaptions(colour ? paintSpeakers(split, next, true) : split)
      toast.success(split.length === before ? 'Every subtitle has its speaker' : `Subtitles split: ${before} → ${split.length}`)
    })

  const rename = (id: number, patch: Partial<SpeakerInfo>) => {
    const next = people.map((p) => (p.id === id ? { ...p, ...patch } : p))
    ctx.patchEdit({ speakers: next })
    if (patch.color && colour) ctx.setCaptions(paintSpeakers(ctx.captions, next, true))
  }

  const toggleColour = (on: boolean) => {
    setColour(on)
    if (people.length) ctx.setCaptions(paintSpeakers(ctx.captions, people, on))
  }

  const cutOut = (p: SpeakerInfo) =>
    void withTurns(`cut${p.id}`, (t) => {
      const ranges = soloRanges(t, p.id)
      if (ranges.length === 0) return void toast.info(`${p.name} is never alone on the sound, so nothing was cut`)
      const items: TidyItem[] = ranges.map(([start, end], i) => ({ id: `spk${p.id}_${i}`, kind: 'dead', start, end, label: p.name, detail: '', confidence: 'high' }))
      ctx.tidyApply(items)
    })

  const cutPicture = () =>
    void withTurns('picture', (t) => {
      const points = changePoints(t).filter((x) => mainClips(ctx.edit.clips).some((c) => x > c.start + 0.2 && x < c.start + (c.srcOut - c.srcIn) / c.speed - 0.2))
      if (points.length === 0) return void toast.info('The speaker never changes, so there is nothing to cut')
      ctx.setClips((prev) => points.reduce((list, x) => splitAt(list, x).clips, prev))
      toast.success(`The picture is cut at ${points.length} change${points.length === 1 ? '' : 's'} of speaker`)
    })

  return (
    <Block icon={<UsersRound className="w-4 h-4" />} title="Speakers" hint="For videos with more than one person">
      {ready === false && <p className="text-[11px] text-amber-300">The speaker model is not installed (engines/nemo-speech and models/ai/ears).</p>}
      <button onClick={find} disabled={!ctx.videoPath || busy !== null || ready === false} className={`${btn.primary} w-full py-1.5 text-[11px] flex items-center justify-center gap-1`}>
        {busy === 'find' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <UsersRound className="w-3.5 h-3.5" />} Find who is speaking
      </button>
      {busy && <p className="text-[10px] text-ink-400">Listening to the recording. The first time takes a little while (about a quarter of its length); after that it is quick.</p>}

      {people.length > 0 && (
        <>
          <div className="space-y-1.5">
            {people.map((p) => {
              const sec = share(turns, p.id)
              return (
                <div key={p.id} className="flex items-center gap-1.5 rounded-lg border border-ink-800 bg-ink-925 px-2 py-1.5">
                  <input type="color" value={p.color} onChange={(e) => rename(p.id, { color: e.target.value.toUpperCase() })} className="w-6 h-6 rounded bg-transparent border border-ink-700 cursor-pointer" aria-label={`Colour of ${p.name}`} />
                  <input value={p.name} onChange={(e) => rename(p.id, { name: e.target.value })} maxLength={24} className={`${inputCls} flex-1 min-w-0`} aria-label={`Name of speaker ${p.id}`} />
                  {turns.length > 0 && <span className="text-[10px] text-ink-500 font-mono shrink-0" title="Time spoken">{sec.toFixed(0)} s</span>}
                  <button onClick={() => cutOut(p)} disabled={busy !== null} className="p-1 text-ink-400 hover:text-rose-300 disabled:opacity-50" title={`Cut ${p.name} out: only the parts where nobody else talks`} aria-label={`Cut ${p.name} out`}>
                    <Scissors className="w-3.5 h-3.5" />
                  </button>
                </div>
              )
            })}
          </div>
          <Toggle checked={colour} onChange={toggleColour} label="Colour subtitles by speaker" hint="Each person's subtitles get their colour" />
          <div className="grid grid-cols-2 gap-1.5">
            <button onClick={splitSubtitles} disabled={busy !== null || ctx.captions.length === 0} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Split a subtitle where the speaker changes and give each its speaker">
              {busy === 'split' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Split className="w-3.5 h-3.5" />} Split subtitles
            </button>
            <button onClick={cutPicture} disabled={busy !== null} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Cut the picture where the person talking changes, so each shot can be zoomed on its own">
              {busy === 'picture' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Scissors className="w-3.5 h-3.5" />} Cut the picture
            </button>
          </div>
        </>
      )}
      <p className="text-[10px] text-ink-500 leading-snug">One person's voice per number, in the order they first speak. Cutting a person out removes only where nobody else talks, and one undo puts everything back.</p>
    </Block>
  )
}
