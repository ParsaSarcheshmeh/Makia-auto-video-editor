import React, { useEffect, useMemo, useState } from 'react'
import { Link2, Plus, Trash2, Copy, Send, Check, Info } from 'lucide-react'
import { toast } from '../../lib/toast'
import { copyPlain, copyRich, formatLinks, validUrl } from '../../lib/links'
import type { Format } from '../../lib/links'

import type { LinkRow } from '../../lib/links'

interface LinkFormatterProps {
  /** Pre-fill from the gallery ("Format for Telegram" on an export). */
  seed?: LinkRow | null
}

const FORMATS: { id: Format; label: string; hint: string }[] = [
  { id: 'rich', label: 'Clickable text', hint: 'Paste into Telegram Desktop / Web, WhatsApp Web, Gmail, Word — the words become the link.' },
  { id: 'markdown', label: 'Markdown', hint: '[text](link) — for Telegram bots, Discord, GitHub, Notion.' },
  { id: 'html', label: 'HTML', hint: '<a href> — for Telegram bots (parse_mode HTML), websites, emails.' },
  { id: 'plain', label: 'Text + link', hint: 'Works everywhere; the link shows next to the words.' },
  { id: 'bbcode', label: 'BBCode', hint: '[url=…] — for forums.' },
]

export const LinkFormatter: React.FC<LinkFormatterProps> = ({ seed }) => {
  const [rows, setRows] = useState<LinkRow[]>([{ text: 'Watch our video 🎬', url: '' }])
  const [copied, setCopied] = useState<Format | null>(null)

  useEffect(() => {
    if (seed) setRows([seed])
  }, [seed])

  const valid = useMemo(
    () => rows.map((r) => ({ text: r.text, url: validUrl(r.url) })).filter((r): r is LinkRow => !!r.url),
    [rows],
  )

  const copy = async (fmt: Format) => {
    if (!valid.length) {
      toast.error('Add a link that starts with http:// or https://')
      return
    }
    const ok =
      fmt === 'rich'
        ? await copyRich(formatLinks(valid, 'rich'), formatLinks(valid, 'plain'))
        : await copyPlain(formatLinks(valid, fmt))
    if (ok) {
      setCopied(fmt)
      window.setTimeout(() => setCopied(null), 1600)
      toast.success(fmt === 'rich' ? 'Copied — paste it into Telegram' : 'Copied')
    } else {
      toast.error('The browser blocked copying — select the preview text and copy it by hand')
    }
  }

  const tgShare = () => {
    const first = valid[0]
    if (!first) {
      toast.error('Add a valid link first')
      return
    }
    const params = new URLSearchParams({ url: first.url, text: first.text })
    window.open(`https://t.me/share/url?${params.toString()}`, '_blank', 'noopener,noreferrer')
  }

  return (
    <div className="rounded-2xl border border-sky-500/30 bg-sky-500/5 p-3 space-y-2">
      <h3 className="h-title flex items-center gap-2">
        <Link2 className="w-4 h-4 text-sky-400" /> Link formatter (Telegram & more)
      </h3>
      <p className="text-[11px] text-ink-400">Turn words into a link people can tap, e.g. “Watch our video” instead of a long address.</p>
      {rows.map((r, i) => {
        const bad = r.url.trim() !== '' && !validUrl(r.url)
        return (
          <div key={i} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_auto] gap-1.5">
            <input
              value={r.text}
              dir="auto"
              onChange={(e) => setRows((rs) => rs.map((x, j) => (j === i ? { ...x, text: e.target.value } : x)))}
              placeholder="Text people see"
              className="bg-ink-950 border border-ink-700 rounded-lg px-2 py-1.5 text-xs"
            />
            <input
              value={r.url}
              onChange={(e) => setRows((rs) => rs.map((x, j) => (j === i ? { ...x, url: e.target.value } : x)))}
              placeholder="https://…"
              className={`bg-ink-950 border rounded-lg px-2 py-1.5 text-xs font-mono ${bad ? 'border-rose-500' : 'border-ink-700'}`}
            />
            <button
              onClick={() => setRows((rs) => (rs.length > 1 ? rs.filter((_, j) => j !== i) : [{ text: '', url: '' }]))}
              className="px-1.5 text-ink-500 hover:text-rose-400"
              aria-label="Remove link"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        )
      })}
      <button onClick={() => setRows((rs) => [...rs, { text: '', url: '' }])} className="text-[11px] text-sky-300 hover:text-sky-200 flex items-center gap-1">
        <Plus className="w-3 h-3" /> Another link
      </button>

      <div className="rounded-lg bg-ink-950 border border-ink-800 p-2 text-sm min-h-[2.5rem]" dir="auto">
        {valid.length === 0 ? (
          <span className="text-[11px] text-ink-600">Preview appears here</span>
        ) : (
          valid.map((r, i) => (
            <div key={i}>
              <a href={r.url} target="_blank" rel="noreferrer noopener" className="text-sky-400 underline underline-offset-2">
                {r.text.trim() || r.url}
              </a>
            </div>
          ))
        )}
      </div>

      <div className="grid grid-cols-2 gap-1.5">
        {FORMATS.map((f) => (
          <button
            key={f.id}
            onClick={() => copy(f.id)}
            title={f.hint}
            className={`py-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1 transition ${
              f.id === 'rich' ? 'col-span-2 bg-signal-600 hover:bg-signal-500 text-white' : 'bg-ink-800 hover:bg-ink-700 text-ink-200'
            }`}
          >
            {copied === f.id ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
            {f.id === 'rich' ? 'Copy clickable text' : f.label}
          </button>
        ))}
        <button onClick={tgShare} className="col-span-2 py-1.5 rounded-lg bg-[#229ED9]/20 border border-[#229ED9]/50 text-[11px] font-semibold text-sky-200 hover:bg-[#229ED9]/30 flex items-center justify-center gap-1">
          <Send className="w-3.5 h-3.5" /> Share to a Telegram chat
        </button>
      </div>
      <div className="text-[10px] text-ink-500 leading-relaxed flex gap-1.5">
        <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
        <span>
          If a chat app drops the link when pasting, make it by hand: <b>Telegram Desktop/Web</b> — select the words, press Ctrl+K, paste the link.{' '}
          <b>Android</b> — select the words → ⋮ → Link. <b>iPhone</b> — select → Format → Link.
        </span>
      </div>
    </div>
  )
}
