import React, { useEffect, useState } from 'react'
import {
  Star,
  Smile,
  Trash2,
  Play,
  Plus,
  Sparkles,
  CheckCheck,
  Loader2,
  Search,
  Clock
} from 'lucide-react'
import type { Caption, Word } from '../../types'
import { withText } from '../../lib/captions'

interface SubtitleInspectorProps {
  captions: Caption[]
  onUpdateCaptions: (updated: Caption[]) => void
  /** Coalesced text edits (typing collapses into a single undo step). */
  onEditText?: (updater: (prev: Caption[]) => Caption[]) => void
  activeCaptionId: string | null
  onSelectCaption: (id: string) => void
  onSeek: (time: number) => void
  onOpenEmojiPicker: (word: Word, captionId: string) => void
  onAutoEmojis: () => void
  onAutoCorrect: () => void
  isNormalizing?: boolean
  /** Extra tools shown under the header (the AI subtitle tools). */
  extraTools?: React.ReactNode
}

const isRTL = (text: string) => /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text)

const clampTime = (v: number) => (Number.isFinite(v) ? Math.max(0, v) : 0)

export const SubtitleInspector: React.FC<SubtitleInspectorProps> = ({
  captions,
  onUpdateCaptions,
  onEditText,
  activeCaptionId,
  onSelectCaption,
  onSeek,
  onOpenEmojiPicker,
  onAutoEmojis,
  onAutoCorrect,
  isNormalizing = false,
  extraTools,
}) => {
  const [searchQuery, setSearchQuery] = useState<string>('')

  // Auto-scroll to active caption card during video playback
  useEffect(() => {
    if (!activeCaptionId) return
    const el = document.getElementById(`cap-card-${activeCaptionId}`)
    if (el) {
      el.scrollIntoView({ block: 'nearest' })
    }
  }, [activeCaptionId])

  const filteredCaptions = captions.filter((c) =>
    searchQuery ? c.text.toLowerCase().includes(searchQuery.toLowerCase()) : true
  )

  // Update a specific caption's text (coalesced into one undo step while typing)
  const handleUpdateCaptionText = (capId: string, newText: string) => {
    // `withText` keeps every unchanged word's own time and flags; a word-by-position rebuild would hand each word
    // after an inserted one the time of the word before it.
    const rebuild = (c: Caption): Caption => (c.id === capId ? withText(c, newText) : c)
    if (onEditText) onEditText((cs) => cs.map(rebuild))
    else onUpdateCaptions(captions.map(rebuild))
  }

  // Edit a caption's start/end numerically; word timings rescale to the new window.
  const handleRetime = (capId: string, field: 'start' | 'end', value: number) => {
    const updated = captions.map((c) => {
      if (c.id !== capId) return c
      let start = c.start
      let end = c.end
      if (field === 'start') start = Math.min(clampTime(value), c.end - 0.1)
      else end = Math.max(clampTime(value), c.start + 0.1)
      const oldSpan = Math.max(0.001, c.end - c.start)
      const newSpan = Math.max(0.001, end - start)
      const words = c.words.map((w) => ({
        ...w,
        start: start + ((w.start - c.start) / oldSpan) * newSpan,
        end: start + ((w.end - c.start) / oldSpan) * newSpan,
      }))
      return { ...c, start, end, words }
    })
    onUpdateCaptions(updated)
  }

  // Toggle word importance
  const handleToggleImportance = (capId: string, wordId: string) => {
    const updated = captions.map((c) => {
      if (c.id !== capId) return c
      const newWords = c.words.map((w) =>
        w.id === wordId ? { ...w, is_important: !w.is_important } : w
      )
      return { ...c, words: newWords }
    })
    onUpdateCaptions(updated)
  }

  // Delete caption
  const handleDeleteCaption = (capId: string) => {
    const updated = captions.filter((c) => c.id !== capId)
    onUpdateCaptions(updated)
  }

  // Add new caption block
  const handleAddCaption = () => {
    const lastCap = captions[captions.length - 1]
    const start = lastCap ? lastCap.end + 0.1 : 0.0
    const end = start + 2.0
    const newCap: Caption = {
      id: `cap_${Date.now()}`,
      start: parseFloat(start.toFixed(2)),
      end: parseFloat(end.toFixed(2)),
      text: 'New Subtitle',
      words: [
        { id: `w_${Date.now()}_1`, text: 'New', start: start, end: start + 1.0 },
        { id: `w_${Date.now()}_2`, text: 'Subtitle', start: start + 1.0, end: end },
      ],
    }
    onUpdateCaptions([...captions, newCap])
    onSelectCaption(newCap.id)
  }

  return (
    <div className="w-full md:w-80 panel-in surface md:border-l flex flex-col h-full select-none shrink-0 z-10">
      {/* Header & Quick Tools */}
      <div className="p-3 chrome-bar border-b flex flex-col gap-2">
        {/* The tool buttons drop under the title when the panel is narrow (a phone), and never break their own words over two lines. */}
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5">
          <span className="h-title flex items-center gap-2 whitespace-nowrap">
            <Clock className="w-3.5 h-3.5 text-signal-400" />
            Subtitle Inspector
          </span>
          <div className="flex items-center gap-1 whitespace-nowrap">
            <button
              onClick={onAutoCorrect}
              disabled={captions.length === 0 || isNormalizing}
              className={`px-2 py-1 rounded border text-[11px] font-semibold flex items-center gap-1 transition ${
                captions.length === 0 || isNormalizing
                  ? 'bg-ink-800/60 text-ink-500 border-ink-700 cursor-not-allowed'
                  : 'bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 border-emerald-500/30'
              }`}
              title="Repair Whisper misspellings, split ZWNJ words and normalise digits (local LLM proofread when available)"
            >
              {isNormalizing ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <CheckCheck className="w-3 h-3" />
              )}
              {isNormalizing ? 'Fixing…' : 'Auto-Correct'}
            </button>
            <button
              onClick={onAutoEmojis}
              className="px-2 py-1 rounded bg-amber-500/10 hover:bg-amber-500/20 text-amber-400 border border-amber-500/30 text-[11px] font-semibold flex items-center gap-1 transition"
              title="Automatically scan transcript and attach contextual emojis"
            >
              <Sparkles className="w-3 h-3" />
              Auto Emojis
            </button>
            <button
              onClick={handleAddCaption}
              className="p-1 rounded bg-signal-600 hover:bg-signal-500 text-white text-xs transition"
              title="Add caption"
            >
              <Plus className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Search */}
        <div className="relative">
          <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-500" />
          <input
            type="text"
            placeholder="Search words..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full bg-ink-850 text-xs text-ink-200 pl-8 pr-3 py-1.5 rounded-lg border border-ink-800 focus:outline-none focus:border-signal-500"
          />
        </div>
      </div>

      {extraTools && <div className="max-h-[55%] overflow-y-auto shrink-0">{extraTools}</div>}

      {/* Subtitle List */}
      <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5">
        {filteredCaptions.length > 0 ? (
          filteredCaptions.map((cap) => {
            const isActive = cap.id === activeCaptionId
            return (
              <div
                key={cap.id}
                id={`cap-card-${cap.id}`}
                onClick={() => onSelectCaption(cap.id)}
                className={`p-3 rounded-xl border lift ${
                  isActive
                    ? 'bg-ink-850 border-signal-500/80 shadow-md shadow-signal-500/15'
                    : 'bg-ink-850/80 border-ink-800/80 hover:border-ink-600'
                }`}
              >
                {/* Top Timing Bar */}
                <div className="flex items-center justify-between text-[11px] font-mono text-ink-400 mb-2">
                  <div className="flex items-center gap-1.5">
                    <button
                      onClick={(e) => {
                        e.stopPropagation()
                        onSeek(cap.start)
                      }}
                      className="p-1 rounded hover:bg-ink-700 text-signal-400 transition"
                      title="Play from here"
                    >
                      <Play className="w-3 h-3" />
                    </button>
                    <input
                      type="number"
                      step={0.05}
                      min={0}
                      value={Number(cap.start.toFixed(2))}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => handleRetime(cap.id, 'start', parseFloat(e.target.value))}
                      className="w-14 bg-ink-925 text-ink-200 px-1 py-0.5 rounded border border-ink-800 focus:outline-none focus:border-signal-500 text-right"
                      title="Start time (s)"
                    />
                    <span className="text-ink-600">→</span>
                    <input
                      type="number"
                      step={0.05}
                      min={0}
                      value={Number(cap.end.toFixed(2))}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => handleRetime(cap.id, 'end', parseFloat(e.target.value))}
                      className="w-14 bg-ink-925 text-ink-200 px-1 py-0.5 rounded border border-ink-800 focus:outline-none focus:border-signal-500 text-right"
                      title="End time (s)"
                    />
                    <span className="text-[10px] text-ink-500">
                      ({(cap.end - cap.start).toFixed(2)}s)
                    </span>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      onClick={(e) => {
                        e.stopPropagation()
                        handleDeleteCaption(cap.id)
                      }}
                      className="p-1 rounded hover:bg-rose-500/20 text-ink-500 hover:text-rose-400 transition"
                      title="Delete caption"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>

                {/* Caption Text Input */}
                <input
                  type="text"
                  dir={isRTL(cap.text) ? 'rtl' : 'ltr'}
                  value={cap.text}
                  onChange={(e) => handleUpdateCaptionText(cap.id, e.target.value)}
                  className={`w-full bg-ink-925 text-xs text-white px-2.5 py-1.5 rounded-lg border border-ink-800 focus:outline-none focus:border-signal-500 mb-2 font-medium ${
                    isRTL(cap.text) ? 'text-right' : 'text-left'
                  }`}
                />

                {/* Word Chips Breakdown */}
                <div
                  dir={isRTL(cap.text) ? 'rtl' : 'ltr'}
                  className="flex flex-wrap gap-1.5 pt-1 border-t border-ink-800/60"
                >
                  {cap.words.map((w) => (
                    <div
                      key={w.id}
                      className={`group/word flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium border transition ${
                        w.is_important
                          ? 'bg-amber-500/10 border-amber-500/40 text-amber-300'
                          : 'bg-ink-800/60 border-ink-700/60 text-ink-300'
                      }`}
                    >
                      {/* Emoji Badge */}
                      {w.emoji && (
                        <span
                          onClick={(e) => {
                            e.stopPropagation()
                            onOpenEmojiPicker(w, cap.id)
                          }}
                          className="cursor-pointer hover:scale-110 transition"
                          title="Change Emoji"
                        >
                          {w.emoji}
                        </span>
                      )}

                      <span style={{ color: w.custom_color || undefined }}>{w.text}</span>

                      {/* Word Quick Actions on Hover */}
                      <div className="flex items-center gap-0.5 ml-1">
                        <button
                          onClick={(e) => {
                            e.stopPropagation()
                            handleToggleImportance(cap.id, w.id)
                          }}
                          className={`p-0.5 rounded hover:bg-ink-700 transition ${
                            w.is_important ? 'text-amber-400' : 'text-ink-500 hover:text-amber-400'
                          }`}
                          title="Toggle Highlight / Emphasis (H)"
                        >
                          <Star className="w-2.5 h-2.5 fill-current" />
                        </button>

                        <button
                          onClick={(e) => {
                            e.stopPropagation()
                            onOpenEmojiPicker(w, cap.id)
                          }}
                          className="p-0.5 rounded hover:bg-ink-700 text-ink-500 hover:text-signal-400 transition"
                          title="Attach Emoji"
                        >
                          <Smile className="w-2.5 h-2.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )
          })
        ) : (
          <div className="text-center py-12 text-ink-500 text-xs">
            No subtitles yet. Click Transcribe to generate them.
          </div>
        )}
      </div>
    </div>
  )
}
