import React, { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Copy, GitMerge, Pin, PinOff, Scissors, Smile, Star, Trash2, Type } from 'lucide-react'
import { duplicate, merge, retime, setWordText, splitAfter, splitAtTime, withText } from '../../lib/captions'
import type { Caption } from '../../types'
import { inputCls } from '../AI/aiUi'
import { NumberField, btn } from '../ui'
import { LookEditor } from './LookEditor'
import type { StudioCtx } from './types'
import { Block, fmtTime } from './ui'

const isRTL = (text: string) => /[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]/.test(text)
const NUDGE = 0.1

/** Edit one subtitle: its words, its timing, what to do with it, and its look. */
export const CaptionInspector: React.FC<{ ctx: StudioCtx; cap: Caption }> = ({ ctx, cap }) => {
  const { captions, setCaptions } = ctx
  const index = captions.findIndex((c) => c.id === cap.id)
  const prev = index > 0 ? captions[index - 1] : null
  const next = index >= 0 && index < captions.length - 1 ? captions[index + 1] : null
  const [wordId, setWordId] = useState<string | null>(null)
  const [wordDraft, setWordDraft] = useState('')
  const [listOpen, setListOpen] = useState(false)
  const textRef = useRef<HTMLTextAreaElement>(null)
  const word = cap.words.find((w) => w.id === wordId) ?? null
  const wordIndex = word ? cap.words.indexOf(word) : -1

  useEffect(() => setWordId(null), [cap.id])
  // The field shows the word picked; typing in it must not be overwritten by the edit it causes.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => setWordDraft(word?.text ?? ''), [word?.id])
  useEffect(() => {
    if (ctx.focusNonce > 0) textRef.current?.focus()
  }, [ctx.focusNonce])

  const change = (fn: (c: Caption) => Caption, opts?: { coalesce?: boolean }) => setCaptions((cs) => cs.map((c) => (c.id === cap.id ? fn(c) : c)), opts)
  const go = (c: Caption | null) => {
    if (!c) return
    ctx.select({ kind: 'caption', id: c.id })
    ctx.seek(c.start)
  }
  const replaceWith = (pieces: Caption[]) => {
    setCaptions((cs) => cs.flatMap((c) => (c.id === cap.id ? pieces : [c])))
    ctx.select({ kind: 'caption', id: pieces[0].id })
  }
  const inside = ctx.currentTime > cap.start + 0.05 && ctx.currentTime < cap.end - 0.05
  const splitHere = () => {
    const parts = splitAtTime(cap, ctx.currentTime)
    if (parts) replaceWith(parts)
  }
  const remove = () => {
    const target = next ?? prev
    setCaptions((cs) => cs.filter((c) => c.id !== cap.id))
    ctx.select(target ? { kind: 'caption', id: target.id } : null)
  }
  const copy = () => {
    const dup = duplicate(cap)
    setCaptions((cs) => cs.flatMap((c) => (c.id === cap.id ? [c, dup] : [c])))
    ctx.select({ kind: 'caption', id: dup.id })
    ctx.seek(dup.start)
  }
  const mergeWith = (other: Caption | null, before: boolean) => {
    if (!other) return
    const joined = before ? merge(other, cap) : merge(cap, other)
    setCaptions((cs) => cs.flatMap((c) => (c.id === cap.id ? (before ? [] : [joined]) : c.id === other.id ? (before ? [joined] : []) : [c])))
    ctx.select({ kind: 'caption', id: joined.id })
  }
  const setWord = (patch: Partial<Caption['words'][number]>) => change((c) => ({ ...c, words: c.words.map((w) => (w.id === wordId ? { ...w, ...patch } : w)) }))
  const setTime = (field: 'start' | 'end', value: number) => change((c) => retime(c, field, value))

  const bounds = ctx.duration > 0 ? ctx.duration : Number.POSITIVE_INFINITY
  const nudge = (field: 'start' | 'end', d: number) => setTime(field, (field === 'start' ? cap.start : cap.end) + d)

  return (
    <div className="space-y-3">
      <Block
        icon={<Type className="w-4 h-4" />}
        title={`Subtitle ${index + 1} of ${captions.length}`}
        right={
          <div className="flex items-center gap-0.5" onClick={(e) => e.stopPropagation()}>
            <button onClick={() => go(prev)} disabled={!prev} className="p-1 rounded text-ink-400 hover:text-white disabled:opacity-30" title="Previous subtitle ( [ )"><ChevronLeft className="w-4 h-4" /></button>
            <button onClick={() => go(next)} disabled={!next} className="p-1 rounded text-ink-400 hover:text-white disabled:opacity-30" title="Next subtitle ( ] )"><ChevronRight className="w-4 h-4" /></button>
            <button
              onClick={() => (ctx.pinned ? ctx.followPlayhead() : ctx.select({ kind: 'caption', id: cap.id }))}
              className={`p-1 rounded ${ctx.pinned ? 'text-signal-300 hover:text-white' : 'text-ink-500 hover:text-white'}`}
              title={ctx.pinned ? 'Pinned: stays on this subtitle. Click to follow the playhead again' : 'Following the playhead. Click to stay on this subtitle'}
            >
              {ctx.pinned ? <Pin className="w-3.5 h-3.5" /> : <PinOff className="w-3.5 h-3.5" />}
            </button>
          </div>
        }
      >
        <textarea
          ref={textRef}
          className={`${inputCls} text-[13px] leading-relaxed resize-none h-[4.5rem] ${isRTL(cap.text) ? 'text-right' : ''}`}
          dir="auto"
          value={cap.text}
          onChange={(e) => change((c) => withText(c, e.target.value), { coalesce: true })}
          placeholder="Type the words of this subtitle"
          aria-label="Subtitle text"
        />

        <div className="flex flex-wrap gap-1.5" dir={isRTL(cap.text) ? 'rtl' : 'ltr'}>
          {cap.words.map((w) => (
            <button
              key={w.id}
              onClick={() => {
                setWordId(w.id === wordId ? null : w.id)
                ctx.seek(w.start)
              }}
              className={`px-2 py-0.5 rounded-md text-[12px] font-medium border transition ${
                w.id === wordId ? 'border-signal-400 bg-signal-500/25 text-white' : w.is_important ? 'border-amber-500/40 bg-amber-500/10 text-amber-200' : 'border-ink-700 bg-ink-800/70 text-ink-200 hover:border-ink-500'
              }`}
              style={w.custom_color ? { color: w.custom_color } : undefined}
              title="Click to edit this word"
            >
              {w.emoji ? `${w.emoji} ` : ''}
              {w.text}
            </button>
          ))}
        </div>

        {word && (
          <div className="rounded-lg border border-signal-500/30 bg-signal-500/5 p-2 space-y-2">
            <input
              className={inputCls}
              dir="auto"
              value={wordDraft}
              onChange={(e) => {
                // One word: to split it in two, edit the whole line above instead.
                const text = e.target.value.replace(/\s+/g, '')
                setWordDraft(text)
                if (text) change((c) => setWordText(c, word.id, text), { coalesce: true })
              }}
              aria-label="This word"
            />
            <div className="flex flex-wrap items-center gap-1.5">
              <button onClick={() => setWord({ is_important: !word.is_important })} className={`px-2 py-1 rounded-md text-[11px] font-semibold flex items-center gap-1 ${word.is_important ? 'bg-amber-500 text-black' : 'bg-ink-800 text-ink-200 hover:bg-ink-700'}`} title="Show this word bigger and in the highlight colour">
                <Star className="w-3 h-3" /> Big
              </button>
              <label className="px-2 py-1 rounded-md text-[11px] bg-ink-800 text-ink-200 flex items-center gap-1 cursor-pointer" title="Colour of this word while it is spoken">
                Colour
                <input type="color" value={word.custom_color || '#ffffff'} onChange={(e) => setWord({ custom_color: e.target.value.toUpperCase() })} className="w-5 h-4 bg-transparent border-0 p-0 cursor-pointer" />
              </label>
              {word.custom_color && <button onClick={() => setWord({ custom_color: null })} className="text-[10px] text-ink-400 hover:text-white">clear colour</button>}
              <button onClick={() => ctx.openEmoji(word, cap.id)} className="px-2 py-1 rounded-md text-[11px] bg-ink-800 text-ink-200 hover:bg-ink-700 flex items-center gap-1"><Smile className="w-3 h-3" /> {word.emoji || 'Emoji'}</button>
              {word.emoji && <button onClick={() => setWord({ emoji: null })} className="text-[10px] text-ink-400 hover:text-white">remove emoji</button>}
              <button
                onClick={() => {
                  const parts = splitAfter(cap, wordIndex)
                  if (parts) replaceWith(parts)
                }}
                disabled={wordIndex >= cap.words.length - 1}
                className="px-2 py-1 rounded-md text-[11px] bg-ink-800 text-ink-200 hover:bg-ink-700 disabled:opacity-40 flex items-center gap-1"
                title="Start a new subtitle after this word"
              >
                <Scissors className="w-3 h-3" /> Split after
              </button>
              <button onClick={() => change((c) => setWordText(c, word.id, ''))} className="px-2 py-1 rounded-md text-[11px] bg-ink-800 text-rose-300 hover:bg-rose-500/20 flex items-center gap-1"><Trash2 className="w-3 h-3" /> Remove</button>
            </div>
            <p className="text-[10px] font-mono text-ink-500">{fmtTime(word.start)} → {fmtTime(word.end)}</p>
          </div>
        )}

        <div className="grid grid-cols-2 gap-2">
          {(['start', 'end'] as const).map((field) => (
            <div key={field} className="space-y-1">
              <div className="text-[10px] text-ink-500 flex justify-between">
                <span>{field === 'start' ? 'Appears' : 'Disappears'}</span>
                <button onClick={() => setTime(field, ctx.currentTime)} className="text-signal-300 hover:text-white" title={`Set it to the playhead (${field === 'start' ? 'I' : 'O'})`}>= playhead</button>
              </div>
              <div className="flex items-center gap-1">
                <button onClick={() => nudge(field, -NUDGE)} className="px-1.5 py-1 rounded bg-ink-800 text-ink-300 hover:bg-ink-700 text-[11px]" aria-label={`${field} 0.1 s earlier`}>−</button>
                <NumberField value={field === 'start' ? cap.start : cap.end} min={0} max={bounds} step={0.05} sibling={field === 'start' ? cap.end : cap.start} isStart={field === 'start'} onChange={(v) => setTime(field, v)} className="flex-1 min-w-0 bg-ink-950 border border-ink-700 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
                <button onClick={() => nudge(field, NUDGE)} className="px-1.5 py-1 rounded bg-ink-800 text-ink-300 hover:bg-ink-700 text-[11px]" aria-label={`${field} 0.1 s later`}>+</button>
              </div>
            </div>
          ))}
        </div>
        <p className="text-[10px] text-ink-500">Lasts {(cap.end - cap.start).toFixed(2)} s. Drag the block on the timeline to move it; drag its edges to stretch.</p>

        <div className="grid grid-cols-2 gap-1.5">
          <button onClick={splitHere} disabled={!inside} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Cut this subtitle in two at the playhead (S)"><Scissors className="w-3.5 h-3.5 text-signal-400" /> Split at playhead</button>
          <button onClick={copy} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Copy this subtitle right after itself (Ctrl+D)"><Copy className="w-3.5 h-3.5" /> Duplicate</button>
          <button onClick={() => mergeWith(prev, true)} disabled={!prev} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`}><GitMerge className="w-3.5 h-3.5 text-emerald-400" /> Join previous</button>
          <button onClick={() => mergeWith(next, false)} disabled={!next} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Join with the next subtitle (M)"><GitMerge className="w-3.5 h-3.5 text-emerald-400" /> Join next</button>
        </div>
        <button onClick={remove} className="w-full py-1.5 rounded-lg text-[11px] text-rose-300 hover:bg-rose-500/15 border border-rose-500/20 flex items-center justify-center gap-1"><Trash2 className="w-3.5 h-3.5" /> Delete this subtitle</button>
      </Block>

      <LookEditor ctx={ctx} cap={cap} />

      <Block title={`All subtitles (${captions.length})`} open={listOpen} onToggle={() => setListOpen((v) => !v)}>
        <div className="max-h-72 overflow-y-auto -mx-1 px-1 space-y-0.5">
          {captions.map((c, i) => (
            <button
              key={c.id}
              onClick={() => go(c)}
              className={`w-full flex items-center gap-2 px-2 py-1 rounded-md text-left text-[11px] ${c.id === cap.id ? 'bg-signal-500/25 text-white' : 'text-ink-300 hover:bg-white/5'}`}
            >
              <span className="w-6 text-right font-mono text-[10px] text-ink-500 shrink-0">{i + 1}</span>
              <span className="font-mono text-[10px] text-ink-500 shrink-0">{fmtTime(c.start)}</span>
              <span dir="auto" className="flex-1 min-w-0 truncate">{c.text}</span>
              {c.look && <span className="text-fuchsia-300 shrink-0" title="Has its own look">✦</span>}
              {ctx.doubtful.some((d) => d.caption_id === c.id) && <span className="w-1.5 h-1.5 rounded-full bg-amber-400 shrink-0" title="Has a doubtful word" />}
            </button>
          ))}
        </div>
      </Block>
    </div>
  )
}
