import React, { useEffect, useState } from 'react'
import { Captions, CheckCheck, Loader2, Mic, ShieldCheck, Undo2, Wand2, Zap } from 'lucide-react'
import { SpokenLanguageSelect } from '../../lib/spokenLanguage'
import { chooseOption, setWordText } from '../../lib/captions'
import { getStatus, useManualTask } from '../../lib/manual'
import type { DoubtfulWord, FixedWord, ManualStatus, SubtitlesResult } from '../../lib/manual'
import { toast } from '../../lib/toast'
import { AiSubtitlePanel } from '../AI/AiSubtitlePanel'
import { Badge, selectCls } from '../AI/aiUi'
import { btn } from '../ui'
import type { StudioCtx } from './types'
import { Block, Seg, TaskLine, fmtTime } from './ui'

const MODE_KEY = 'vse:subs-mode'

/** Make the subtitles, then settle the words the AI was not sure about. */
export const SubtitleMaker: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [mode, setMode] = useState<'accurate' | 'fast'>(() => {
    try {
      return localStorage.getItem(MODE_KEY) === 'fast' ? 'fast' : 'accurate'
    } catch {
      return 'accurate'
    }
  })
  const [highlight, setHighlight] = useState(true)
  const [status, setStatus] = useState<ManualStatus | null>(null)
  const [more, setMore] = useState(false)
  const [showFixed, setShowFixed] = useState(false)
  const task = useManualTask<SubtitlesResult>()
  const { captions, doubtful, fixed } = ctx

  useEffect(() => {
    getStatus().then(setStatus).catch(() => undefined)
  }, [])

  const pickMode = (m: 'accurate' | 'fast') => {
    setMode(m)
    try {
      localStorage.setItem(MODE_KEY, m)
    } catch {
      /* non-fatal */
    }
  }

  const make = async () => {
    if (!ctx.videoPath) return toast.info('Open a video first')
    if (mode === 'fast') return ctx.fastTranscribe()
    const res = await task.run('/api/manual/subtitles', { video_path: ctx.videoPath, language: ctx.language, listen: true, highlight, pacing: 'rapid' })
    if (!res) return
    ctx.pauseLearning()
    ctx.setCaptions(ctx.mapTranscript(res.captions))
    ctx.setDoubtful(res.doubtful)
    ctx.setFixed(res.fixed)
    toast.success(`${res.captions.length} subtitles · ${res.doubtful.length} doubtful word${res.doubtful.length === 1 ? '' : 's'} to check. Ctrl+Z undoes this.`)
  }

  const live = doubtful.filter((d) => ctx.captions.some((c) => c.id === d.caption_id && c.words.some((w) => w.id === d.word_id)))
  const liveFixed = fixed.filter((f) => ctx.captions.some((c) => c.id === f.caption_id && c.words.some((w) => w.id === f.word_id)))

  const settle = (d: DoubtfulWord, option: string) => {
    ctx.setCaptions((cs) => cs.map((c) => (c.id === d.caption_id ? chooseOption(c, d.word_id, option) : c)))
    ctx.setDoubtful(doubtful.filter((x) => x.id !== d.id))
  }
  const putBack = (f: FixedWord) => {
    ctx.pauseLearning()
    ctx.setCaptions((cs) => cs.map((c) => (c.id === f.caption_id ? setWordText(c, f.word_id, f.before) : c)))
    ctx.setFixed(fixed.filter((x) => x.id !== f.id))
  }
  const look = (id: string, t: number) => {
    ctx.select({ kind: 'caption', id })
    ctx.seek(t)
  }
  const busy = task.running || ctx.isTranscribing
  const brainOk = !!status?.accurate_subtitles

  return (
    <Block
      icon={<Captions className="w-4 h-4" />}
      title="Subtitles"
      hint={captions.length ? `${captions.length} subtitles${live.length ? ` · ${live.length} doubtful word${live.length === 1 ? '' : 's'}` : ''}` : 'Write the words of the video'}
      right={captions.length > 0 && live.length === 0 && doubtful.length === 0 ? <Badge tone="emerald">ready</Badge> : undefined}
    >
      <Seg
        value={mode}
        onChange={(m) => pickMode(m as 'accurate' | 'fast')}
        options={[
          { id: 'accurate', label: 'Accurate · AI checks the words', title: 'Two speech recognisers (for Persian the Persian model and Whisper) and the AI model all listen; it votes on words they disagree about (about 20 s per minute of video)' },
          { id: 'fast', label: 'Fast', title: 'The speech model alone, a few seconds' },
        ]}
      />
      {mode === 'accurate' && !brainOk && status && (
        <p className="text-[10px] text-amber-300 leading-snug">
          The AI model is not set up, so Accurate would only use the speech model. <button className="underline font-semibold" onClick={ctx.openModels}>Open AI Models</button> and install Gemma 4 E2B.
        </p>
      )}
      <div className="flex items-center gap-2">
        <SpokenLanguageSelect className={`${selectCls} flex-1`} label="Spoken language" />
        <label className="flex items-center gap-1.5 text-[11px] text-ink-300 cursor-pointer whitespace-nowrap" title="Pick a few key words per subtitle to show bigger">
          <input type="checkbox" className="accent-signal-500" checked={highlight} onChange={(e) => setHighlight(e.target.checked)} disabled={mode === 'fast'} />
          Big key words
        </label>
      </div>
      <button onClick={() => void make()} disabled={busy || !ctx.videoPath} className={`${btn.primary} w-full py-2 text-xs flex items-center justify-center gap-1.5`}>
        {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Mic className="w-4 h-4" />}
        {busy ? 'Working…' : captions.length ? 'Make the subtitles again' : 'Make subtitles'}
      </button>
      <TaskLine task={task} onDismiss={task.clearError} />
      {ctx.isTranscribing && ctx.progress && (
        <p className="text-[11px] text-ink-400" aria-live="polite">
          Listening… {Math.round(ctx.progress.percent || 0)}%
        </p>
      )}

      {captions.length > 0 && (
        <>
          <div className="flex gap-1.5">
            <button onClick={ctx.autoCorrect} disabled={ctx.isNormalizing} className={`${btn.soft} flex-1 py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Repair spelling, half-spaces and digits; the AI model proofreads when one is set up">
              {ctx.isNormalizing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCheck className="w-3.5 h-3.5 text-emerald-400" />}
              Fix spelling
            </button>
            <button onClick={() => setMore((v) => !v)} className={`${btn.soft} flex-1 py-1.5 text-[11px] flex items-center justify-center gap-1`}>
              <Wand2 className="w-3.5 h-3.5 text-signal-400" /> More AI tools
            </button>
          </div>
          {more && (
            <div className="-mx-1">
              <AiSubtitlePanel
                captions={captions}
                onUpdateCaptions={(next) => ctx.setCaptions(next)}
                language={ctx.language}
                videoPath={ctx.videoPath}
                onSelectCaption={(id) => ctx.select({ kind: 'caption', id })}
                onSeek={ctx.seek}
                onOpenModels={ctx.openModels}
              />
            </div>
          )}
        </>
      )}

      {live.length > 0 && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-2.5 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-bold text-amber-200">
            <ShieldCheck className="w-3.5 h-3.5" /> Check these words ({live.length})
            <span className="flex-1" />
            <button className="text-[10px] font-normal text-ink-400 hover:text-white" onClick={() => ctx.setDoubtful([])}>
              Keep all as they are
            </button>
          </div>
          <p className="text-[10px] text-ink-400 leading-snug">The AI was not sure about these. Click the right word; the wrong ones disappear.</p>
          {live.map((d) => {
            const cap = captions.find((c) => c.id === d.caption_id)
            return (
              <div key={d.id} className="rounded-lg bg-ink-925 border border-ink-800 p-2">
                <button onClick={() => look(d.caption_id, d.t)} className="w-full flex items-center gap-2 text-left" title="Jump to it">
                  <span className="font-mono text-[10px] text-ink-500 shrink-0">{fmtTime(d.t)}</span>
                  <span dir="auto" className="flex-1 min-w-0 truncate text-[11px] text-ink-300">
                    {cap?.words.map((w, i) => (
                      <span key={w.id} className={w.id === d.word_id ? 'text-amber-300 font-bold underline decoration-dotted' : ''}>
                        {i > 0 ? ' ' : ''}
                        {w.text}
                      </span>
                    ))}
                  </span>
                </button>
                <div className="flex flex-wrap gap-1 mt-1.5" dir="auto">
                  {d.options.map((o, i) => (
                    <button
                      key={`${d.id}_${i}`}
                      onClick={() => settle(d, o)}
                      className={`px-2 py-0.5 rounded-md text-[11px] font-semibold border transition ${
                        i === 0 ? 'border-ink-600 text-ink-200 hover:bg-ink-700' : 'border-signal-500/50 text-signal-200 hover:bg-signal-500/20'
                      }`}
                      title={`${Math.round((d.probs[i] ?? 0) * 100)}% sure`}
                    >
                      {o} <span className="text-[9px] opacity-60">{Math.round((d.probs[i] ?? 0) * 100)}%</span>
                    </button>
                  ))}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {liveFixed.length > 0 && (
        <div className="rounded-xl border border-ink-800 p-2.5">
          <button className="w-full flex items-center gap-1.5 text-[11px] font-semibold text-ink-300" onClick={() => setShowFixed((v) => !v)} aria-expanded={showFixed}>
            <Zap className="w-3.5 h-3.5 text-emerald-400" /> The AI fixed {liveFixed.length} word{liveFixed.length === 1 ? '' : 's'}
            <span className="flex-1" />
            <span className="text-[10px] font-normal text-ink-500">{showFixed ? 'hide' : 'show'}</span>
          </button>
          {showFixed && (
            <div className="mt-2 space-y-1">
              {liveFixed.map((f) => (
                <div key={f.id} className="flex items-center gap-2 text-[11px]">
                  <button className="font-mono text-[10px] text-ink-500 hover:text-white" onClick={() => look(f.caption_id, f.t)}>
                    {fmtTime(f.t)}
                  </button>
                  <span dir="auto" className="flex-1 min-w-0 truncate">
                    <span className="text-rose-300 line-through">{f.before}</span> → <span className="text-emerald-300">{f.after}</span>
                  </span>
                  <button onClick={() => putBack(f)} className="p-1 text-ink-500 hover:text-white" title="Put the original word back">
                    <Undo2 className="w-3 h-3" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </Block>
  )
}
