import React, { useEffect, useRef, useState } from 'react'
import { BrainCircuit, Loader2, NotebookPen, Pin, PinOff, Play, Plus, Scissors, Trash2, Wand2 } from 'lucide-react'
import { addCorrection, deleteCorrection, forgetNotebookItem, getMemory, getNotebook, reviewNotebook, savePrefs, setSubtitleRule, updateCorrection } from '../../lib/memory'
import type { Correction, SubtitleNotebook } from '../../lib/memory'
import type { TidyItem } from '../../lib/tidy'
import { getJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { inputCls } from '../AI/aiUi'
import { Slider, Toggle, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block } from './ui'

const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}.${Math.floor((t % 1) * 10)}`
const TONE: Record<TidyItem['kind'], string> = { dead: 'bg-ink-500/20 text-ink-200', hiccup: 'bg-rose-500/20 text-rose-200', filler: 'bg-amber-500/20 text-amber-200', stretch: 'bg-signal-500/20 text-signal-200' }
/** How tight a pause may be left: the shortest pause that is cut, and the breath of it that stays. */
const PACE = [
  { id: 'gentle', label: 'Gentle', gap: 0.8, keep: 0.35 },
  { id: 'normal', label: 'Normal', gap: 0.5, keep: 0.2 },
  { id: 'tight', label: 'Tight', gap: 0.35, keep: 0.12 },
]

/**
 * Tighten the video: find the stretches where nobody talks and nothing is heard, and the hiccups (a phrase said, stumbled on,
 * then said again properly), and cut them all out in one step. Scan first to look at each one, or let it do everything.
 */
export const TidyPanel: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [deadAir, setDeadAir] = useState(true)
  const [hiccups, setHiccups] = useState(true)
  const [fillers, setFillers] = useState(true)
  const [minGap, setMinGap] = useState(0.5)
  const [keep, setKeep] = useState(0.2)
  const [items, setItems] = useState<TidyItem[] | null>(null)
  const [notes, setNotes] = useState<string[]>([])
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [busy, setBusy] = useState<'scan' | 'auto' | null>(null)
  const loaded = useRef(false)
  const [ear, setEar] = useState<boolean | null>(null)
  useEffect(() => {
    getJSON<{ ear: boolean }>('/api/manual/tidy/status').then((r) => setEar(r.ear)).catch(() => undefined)
  }, [])

  // The settings are remembered between sessions (backend/learn.py keeps them with what it has learned).
  useEffect(() => {
    getMemory()
      .then((m) => {
        const p = m.prefs
        if (typeof p['tidy2.dead_air'] === 'boolean') setDeadAir(p['tidy2.dead_air'])
        if (typeof p['tidy2.hiccups'] === 'boolean') setHiccups(p['tidy2.hiccups'])
        if (typeof p['tidy2.fillers'] === 'boolean') setFillers(p['tidy2.fillers'])
        if (typeof p['tidy2.min_gap'] === 'number') setMinGap(p['tidy2.min_gap'])
        if (typeof p['tidy2.keep'] === 'number') setKeep(p['tidy2.keep'])
      })
      .catch(() => undefined)
      .finally(() => {
        loaded.current = true
      })
  }, [])
  useEffect(() => {
    if (!loaded.current) return
    const timer = window.setTimeout(() => void savePrefs({ 'tidy2.dead_air': deadAir, 'tidy2.hiccups': hiccups, 'tidy2.fillers': fillers, 'tidy2.min_gap': minGap, 'tidy2.keep': keep }).catch(() => undefined), 600)
    return () => window.clearTimeout(timer)
  }, [deadAir, hiccups, fillers, minGap, keep])

  const options = { deadAir, hiccups, fillers, minGap, keep }
  const sure = (i: TidyItem) => i.confidence === 'high'

  const scan = async (auto: boolean) => {
    if (!ctx.videoPath || (!deadAir && !hiccups && !fillers)) return
    setBusy(auto ? 'auto' : 'scan')
    try {
      const res = await ctx.tidyScan(options)
      setNotes(res.notes)
      if (auto) {
        const chosen = res.items.filter(sure)
        if (chosen.length === 0) {
          setItems(res.items)
          setPicked(new Set())
          toast.info(res.items.length ? 'Only doubtful ones were found. Look at them in the list.' : 'Nothing to cut: no pauses, hiccups or thinking sounds found')
        } else {
          ctx.tidyApply(chosen)
          setItems(null)
        }
      } else {
        setItems(res.items)
        setPicked(new Set(res.items.filter(sure).map((i) => i.id)))
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'The scan failed')
    } finally {
      setBusy(null)
    }
  }

  const chosen = (items ?? []).filter((i) => picked.has(i.id))
  const seconds = chosen.reduce((s, i) => s + (i.end - i.start), 0)
  const toggle = (id: string) =>
    setPicked((p) => {
      const n = new Set(p)
      if (n.has(id)) n.delete(id)
      else n.add(id)
      return n
    })

  return (
    <Block icon={<Scissors className="w-4 h-4" />} title="Tighten the video" hint="Cut out pauses, umm and emm, and hiccups so it moves">
      <div className="grid grid-cols-1 gap-y-0.5">
        <Toggle checked={deadAir} onChange={setDeadAir} label="Pauses and dead air" hint="Nobody talking and nothing heard" />
        <Toggle checked={fillers} onChange={setFillers} label="Umm, emm and drawn-out sounds" hint={ear ? '«امممم», «اوم», um, uh: an AI model listens for them, even when the subtitles do not show them' : '«امممم», «اوم», um, uh: found by measuring the sound (the AI listening model is not installed)'} />
        <Toggle checked={hiccups} onChange={setHiccups} label="Hiccups" hint="A phrase said, stumbled on, then said again properly" />
      </div>
      {deadAir && (
        <>
          <div className="grid grid-cols-3 gap-1" role="group" aria-label="How tight">
            {PACE.map((p) => {
              const on = Math.abs(minGap - p.gap) < 0.01 && Math.abs(keep - p.keep) < 0.01
              return <button key={p.id} onClick={() => { setMinGap(p.gap); setKeep(p.keep) }} aria-pressed={on} className={`py-1 rounded-md text-[11px] border ${on ? 'border-signal-400 bg-signal-500/20 text-white' : 'border-ink-700 text-ink-300 hover:bg-ink-800'}`}>{p.label}</button>
            })}
          </div>
          <Slider label="Cut pauses longer than" value={`${minGap.toFixed(2)} s`} min={0.25} max={3} step={0.05} v={minGap} onChange={setMinGap} accent="cyan" />
          <Slider label="Leave a breath of" value={`${keep.toFixed(2)} s`} min={0} max={0.8} step={0.05} v={keep} onChange={setKeep} accent="cyan" />
        </>
      )}
      <div className="grid grid-cols-2 gap-1.5">
        <button onClick={() => void scan(false)} disabled={!ctx.videoPath || busy !== null || (!deadAir && !hiccups && !fillers)} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`}>
          {busy === 'scan' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null} Find them
        </button>
        <button onClick={() => void scan(true)} disabled={!ctx.videoPath || busy !== null || (!deadAir && !hiccups && !fillers)} className={`${btn.primary} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Find them and cut everything that is certain, in one step">
          {busy === 'auto' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />} Tighten it for me
        </button>
      </div>
      {busy && <p className="text-[10px] text-ink-400">Listening to the recording and writing down every word as it is said. The first time takes a little while; the next scan of the same file is quick.</p>}
      {notes.map((n) => <p key={n} className="text-[10px] text-amber-300">{n}</p>)}

      {items && (
        <div className="space-y-1.5">
          {items.length === 0 ? (
            <p className="text-[11px] text-ink-400">Nothing found. The video is already tight.</p>
          ) : (
            <>
              <div className="flex items-center gap-2 text-[11px] text-ink-300">
                <span className="flex-1">{items.length} found · {chosen.length} picked · <b className="text-white">{seconds.toFixed(1)} s</b> goes</span>
                <button onClick={() => setPicked(new Set(items.map((i) => i.id)))} className="text-ink-400 hover:text-white">all</button>
                <button onClick={() => setPicked(new Set())} className="text-ink-400 hover:text-white">none</button>
              </div>
              <div className="max-h-64 overflow-y-auto space-y-1 pr-0.5">
                {items.map((i) => (
                  <div key={i.id} className={`flex items-start gap-2 rounded-lg border px-2 py-1.5 ${picked.has(i.id) ? 'border-signal-500/40 bg-signal-500/5' : 'border-ink-800 bg-ink-925'}`}>
                    <input type="checkbox" checked={picked.has(i.id)} onChange={() => toggle(i.id)} className="mt-1 accent-signal-500" aria-label={`Cut ${i.label} at ${clock(i.start)}`} />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-1.5 text-[11px]">
                        <span className={`px-1.5 rounded ${TONE[i.kind]}`}>{i.label}</span>
                        <span className="font-mono text-ink-400">{clock(i.start)}</span>
                        <span className="text-ink-500">{(i.end - i.start).toFixed(1)} s</span>
                        {i.confidence === 'medium' && <span className="text-amber-300" title="Could be on purpose: it is not picked for you">maybe</span>}
                      </div>
                      <div className="text-[11px] text-ink-300 truncate" dir="auto" title={i.detail}>{i.detail}</div>
                    </div>
                    <button onClick={() => ctx.seek(Math.max(0, i.start - 0.8))} className="p-1 text-ink-400 hover:text-white" title="Play from just before it" aria-label={`Go to ${clock(i.start)}`}><Play className="w-3.5 h-3.5" /></button>
                  </div>
                ))}
              </div>
              <button
                onClick={() => {
                  ctx.tidyApply(chosen)
                  setItems(null)
                }}
                disabled={chosen.length === 0}
                className={`${btn.primary} w-full py-1.5 text-[11px] flex items-center justify-center gap-1`}
              >
                <Scissors className="w-3.5 h-3.5" /> Cut the {chosen.length} picked ({seconds.toFixed(1)} s)
              </button>
            </>
          )}
        </div>
      )}
      <p className="text-[10px] text-ink-500 leading-snug">Everything after a cut moves with it (subtitles, pictures, titles, sounds), and one undo puts it all back.</p>
    </Block>
  )
}

/** What the studio has learned from the user's wording fixes: every pair, switchable, pinnable, removable, plus adding one by hand. */
export const MemoryPanel: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [list, setList] = useState<Correction[] | null>(null)
  const [wrong, setWrong] = useState('')
  const [right, setRight] = useState('')
  const [error, setError] = useState('')

  const refresh = () => getMemory().then((m) => setList(m.corrections)).catch(() => setError('Could not read the memory'))
  useEffect(() => {
    void refresh()
  }, [ctx.memoryTick])

  const run = async (job: () => Promise<unknown>) => {
    setError('')
    try {
      await job()
      await refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'That did not work')
    }
  }
  const active = list?.filter((c) => c.enabled && c.scope !== 'held').length ?? 0

  return (
    <Block icon={<BrainCircuit className="w-4 h-4" />} title="What I have learned" hint={list ? `${active} fix${active === 1 ? '' : 'es'} remembered for every video` : 'Reading the memory…'}>
      <p className="text-[10px] text-ink-500 leading-snug">When you correct the wording of a subtitle, the fix is remembered and used on later subtitles, in every session. Every fix is checked before it is used: a fix seen once, a very common word is used only next to the same words, and a swap between two real words only where the AI model agrees (Auto Edit) or next to the same words; a fix that puts in a word that is not a word, or that you changed back later, is held back (the note says why). A fix also covers the word with an ending (<span dir="rtl">«قضا» fixes «قضاهایی»</span>); the <b>ها</b> button turns that off for one fix.</p>
      <div className="grid grid-cols-[1fr_auto_1fr_auto] items-center gap-1.5">
        <input value={wrong} onChange={(e) => setWrong(e.target.value)} placeholder="wrong" className={inputCls} dir="auto" maxLength={60} aria-label="Wrong word" />
        <span className="text-ink-500">→</span>
        <input value={right} onChange={(e) => setRight(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && wrong.trim() && right.trim() && void run(async () => { await addCorrection(wrong, right); setWrong(''); setRight('') })} placeholder="right" className={inputCls} dir="auto" maxLength={60} aria-label="Right word" />
        <button onClick={() => void run(async () => { await addCorrection(wrong, right); setWrong(''); setRight('') })} disabled={!wrong.trim() || !right.trim()} className={`${btn.soft} p-2`} title="Remember this fix" aria-label="Add the fix"><Plus className="w-3.5 h-3.5" /></button>
      </div>
      {error && <p className="text-[11px] text-rose-300" role="alert">{error}</p>}
      <button onClick={ctx.applyMemory} disabled={ctx.captions.length === 0} className={`${btn.soft} w-full py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Fix the subtitles that are on the timeline now">
        <Wand2 className="w-3.5 h-3.5 text-signal-400" /> Fix the subtitles now
      </button>
      <div className="max-h-56 overflow-y-auto space-y-1 pr-0.5">
        {list?.map((c) => (
          <div key={c.id} className={`flex items-center gap-1.5 rounded-lg border border-ink-800 bg-ink-925 px-2 py-1 text-[12px] ${c.enabled && c.scope !== 'held' ? '' : 'opacity-50'}`} title={c.note || undefined}>
            <span className="flex-1 min-w-0 truncate" dir="auto" title={`${c.wrong} → ${c.right}`}>
              <span className="text-rose-300 line-through decoration-rose-400/50">{c.wrong}</span> <span className="text-ink-500">→</span> <span className="text-emerald-300">{c.right}</span>
            </span>
            {c.scope === 'held' && <span className="text-[9px] px-1 rounded bg-rose-500/20 text-rose-200" title={c.note}>held back</span>}
            {c.scope === 'context' && <span className="text-[9px] px-1 rounded bg-amber-500/20 text-amber-200" title={c.note}>same words only</span>}
            {c.scope === 'verify' && <span className="text-[9px] px-1 rounded bg-signal-500/20 text-signal-200" title={c.note}>AI checks</span>}
            <span className="text-[10px] font-mono text-ink-500" title="Times you made this fix">×{c.count}</span>
            <button onClick={() => void run(() => updateCorrection(c.id, { pinned: !c.pinned }))} className={`p-1 ${c.pinned || c.source === 'manual' ? 'text-signal-300' : 'text-ink-500 hover:text-white'}`} title={c.pinned ? 'Pinned: used everywhere' : 'Pin: use it everywhere'} aria-label={c.pinned ? 'Unpin' : 'Pin'}>
              {c.pinned ? <Pin className="w-3 h-3" /> : <PinOff className="w-3 h-3" />}
            </button>
            <button onClick={() => void run(() => updateCorrection(c.id, { inflect: !c.inflect }))} className={`px-1 text-[10px] rounded ${c.inflect ? 'text-signal-300 bg-signal-500/15' : 'text-ink-500 line-through'}`} title={c.inflect ? 'Also fixes the word with an ending: «قضا» fixes «قضاهایی» too. Click to use only the exact word' : 'Only the exact word. Click to cover endings too'} aria-pressed={c.inflect} aria-label={`Endings for ${c.wrong}`}>ها</button>
            <input type="checkbox" checked={c.enabled} onChange={() => void run(() => updateCorrection(c.id, { enabled: !c.enabled }))} className="accent-signal-500" title="On / off" aria-label={`Use ${c.wrong} → ${c.right}`} />
            <button onClick={() => void run(() => deleteCorrection(c.id))} className="p-1 text-ink-500 hover:text-rose-400" title="Forget this" aria-label={`Forget ${c.wrong}`}><Trash2 className="w-3 h-3" /></button>
          </div>
        ))}
      </div>
    </Block>
  )
}

const EDIT_WORD: Record<string, string> = { add: 'added', delete: 'deleted', change: 'changed', split: 'split', merge: 'joined' }

/**
 * The notebook of subtitle edits: every subtitle added, deleted or re-worded by hand, the reason the AI model found for it, and the
 * rules those reasons were boiled down to. The rules are what the next video's subtitles are written with; each can be switched off
 * or forgotten. Reasons are written while the graphics card is idle, or at once with the button.
 */
export const NotebookPanel: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [book, setBook] = useState<SubtitleNotebook | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const refresh = () => getNotebook().then(setBook).catch(() => setError('Could not read the notebook'))
  useEffect(() => {
    void refresh()
  }, [ctx.memoryTick])
  // While reasons are being written, look again every few seconds until none is waiting.
  useEffect(() => {
    if (!busy) return
    const timer = window.setInterval(() => {
      void getNotebook().then((b) => {
        setBook(b)
        if (b.waiting === 0) setBusy(false)
      }).catch(() => setBusy(false))
    }, 4000)
    const stop = window.setTimeout(() => setBusy(false), 120000)
    return () => {
      window.clearInterval(timer)
      window.clearTimeout(stop)
    }
  }, [busy])

  const run = async (job: () => Promise<unknown>) => {
    setError('')
    try {
      await job()
      await refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'That did not work')
    }
  }
  const think = () => run(async () => {
    const res = await reviewNotebook()
    if (!res.started) return void toast.info('The AI model is busy with a job. The reasons are written when it is free.')
    setBusy(true)
  })
  const rules = book?.rules ?? []
  const notes = book?.notes ?? []
  const hint = !book ? 'Reading the notebook…' : notes.length + rules.length === 0 ? 'Nothing noted yet' : `${rules.filter((r) => r.on).length} rule${rules.filter((r) => r.on).length === 1 ? '' : 's'} from your edits${book.waiting ? `, ${book.waiting} edit${book.waiting === 1 ? '' : 's'} waiting for a reason` : ''}`

  return (
    <Block icon={<NotebookPen className="w-4 h-4" />} title="Why you edited" hint={hint}>
      <p className="text-[10px] text-ink-500 leading-snug">Every subtitle you add, delete or re-word is noted here. When the AI model is free it reads each edit and writes down why you made it, and now and then it boils the reasons down to a few rules. The next video's subtitles are checked against those rules.</p>
      {error && <p className="text-[11px] text-rose-300" role="alert">{error}</p>}
      <button onClick={() => void think()} disabled={busy || !book || (book.waiting === 0 && book.unfolded === 0)} className={`${btn.soft} w-full py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Write the reasons for the waiting edits and rewrite the rules from them">
        {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <BrainCircuit className="w-3.5 h-3.5 text-signal-400" />} {busy ? 'Thinking about your edits…' : 'Think about my edits now'}
      </button>
      {rules.length > 0 && (
        <div className="space-y-1">
          <p className="eyebrow">Rules for the next subtitles</p>
          {rules.map((r) => (
            <div key={r.id} className={`flex items-start gap-1.5 rounded-lg border border-ink-800 bg-ink-925 px-2 py-1.5 text-[11px] leading-snug ${r.on ? '' : 'opacity-50'}`}>
              <span className="flex-1 min-w-0 text-ink-200" dir="auto">{r.text}</span>
              <span className="text-[10px] font-mono text-ink-500 pt-0.5" title="Edits behind this rule">×{r.support}</span>
              <input type="checkbox" checked={r.on} onChange={() => void run(() => setSubtitleRule(r.id, !r.on))} className="accent-signal-500 mt-0.5" title="On / off" aria-label={`Use the rule: ${r.text}`} />
              <button onClick={() => void run(() => forgetNotebookItem(r.id))} className="p-0.5 text-ink-500 hover:text-rose-400" title="Forget this rule" aria-label={`Forget the rule: ${r.text}`}><Trash2 className="w-3 h-3" /></button>
            </div>
          ))}
        </div>
      )}
      {notes.length > 0 && (
        <div className="space-y-1">
          <p className="eyebrow">Your edits</p>
          <div className="max-h-64 overflow-y-auto space-y-1 pr-0.5">
            {notes.map((n) => (
              <div key={n.id} className="rounded-lg border border-ink-800 bg-ink-925 px-2 py-1.5 text-[11px] leading-snug">
                <div className="flex items-start gap-1.5">
                  <span className="text-[9px] px-1 rounded bg-ink-700/60 text-ink-300 mt-0.5 shrink-0">{EDIT_WORD[n.kind] ?? n.kind}</span>
                  <span className="flex-1 min-w-0" dir="auto">
                    {n.before && <span className="text-rose-300 line-through decoration-rose-400/50">{n.before}</span>}
                    {n.before && n.after && <span className="text-ink-500"> → </span>}
                    {n.after && <span className="text-emerald-300">{n.after}</span>}
                  </span>
                  <button onClick={() => void run(() => forgetNotebookItem(n.id))} className="p-0.5 text-ink-500 hover:text-rose-400 shrink-0" title="Forget this edit" aria-label="Forget this edit"><Trash2 className="w-3 h-3" /></button>
                </div>
                <p className={`mt-1 ${n.reviewed ? 'text-ink-400' : 'text-ink-600 italic'}`}>{n.reviewed ? n.why : 'Waiting for the AI model to read it'}</p>
                {n.reviewed && n.lesson && <p className="mt-0.5 text-signal-300/90">Next time: {n.lesson}</p>}
              </div>
            ))}
          </div>
        </div>
      )}
    </Block>
  )
}
