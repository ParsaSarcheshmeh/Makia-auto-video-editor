import React, { useEffect, useRef, useState } from 'react'
import { Download, Loader2, Mic2, Quote } from 'lucide-react'
import { toast } from '../../lib/toast'
import { speechInstall, speechSay, speechStatus } from '../../lib/manual'
import type { SpeechStatus, SpokenLine } from '../../lib/manual'
import { inputCls } from '../AI/aiUi'
import { Slider, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block, Seg } from './ui'

const isPersian = (text: string) => /[؀-ۿ]/.test(text)

/**
 * Type a line, pick a voice, and it is spoken and put on the timeline as a sound at the playhead (backend/manual/speech.py).
 * The voices are small Piper voices that run on the processor; each is downloaded once, with a button here.
 */
export const VoiceMaker: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [status, setStatus] = useState<SpeechStatus | null>(null)
  const [text, setText] = useState('')
  const [voice, setVoice] = useState('')
  const [speed, setSpeed] = useState(1)
  const [busy, setBusy] = useState(false)
  const [last, setLast] = useState<SpokenLine | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const poll = useRef<number | null>(null)

  const refresh = () =>
    speechStatus()
      .then((s) => {
        setStatus(s)
        setVoice((v) => v || s.voices.find((x) => x.installed)?.id || s.voices[0]?.id || '')
        return s
      })
      .catch(() => setFailed('Could not reach the server'))

  useEffect(() => {
    void refresh()
    return () => {
      if (poll.current) window.clearInterval(poll.current)
    }
  }, [])

  // While a voice is downloading, ask for its progress every second and a half.
  const downloading = status?.voices.some((v) => v.download && (v.download.state === 'running' || v.download.state === 'queued'))
  useEffect(() => {
    if (!downloading) return
    poll.current = window.setInterval(() => void refresh(), 1500)
    return () => {
      if (poll.current) window.clearInterval(poll.current)
    }
  }, [downloading])

  const picked = status?.voices.find((v) => v.id === voice)
  const caption = ctx.selection?.kind === 'caption' ? ctx.captions.find((c) => c.id === ctx.selection!.id) : null
  const language = text && isPersian(text) ? 'fa' : text ? 'en' : null
  const mismatch = picked && language && picked.language !== language

  const download = async () => {
    if (!picked) return
    try {
      await speechInstall(picked.id)
      void refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Could not start the download')
    }
  }

  const speak = async (place: boolean) => {
    if (!picked || !text.trim()) return
    setBusy(true)
    setFailed(null)
    try {
      const out = await speechSay(text, picked.id, speed)
      setLast(out)
      if (place) {
        await ctx.addSound(out, caption ? caption.start : undefined)
        toast.success(`Voice added at ${(caption ? caption.start : ctx.currentTime).toFixed(1)} s`)
      }
    } catch (err) {
      setFailed(err instanceof Error ? err.message : 'Could not speak that')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Block icon={<Mic2 className="w-4 h-4" />} title="Voice from text" hint="Type a line and a voice reads it; it lands on the timeline as a sound">
      {status && !status.engine && <p className="text-[11px] text-amber-300">The speech engine is not installed on this computer. Install it with <code className="font-mono">pip install piper-tts</code> and restart.</p>}
      {caption && (
        <button onClick={() => setText(caption.text)} className={`${btn.soft} w-full py-1.5 text-[11px] flex items-center justify-center gap-1.5`} title="Copy the picked subtitle here; the voice will start where that subtitle starts">
          <Quote className="w-3.5 h-3.5 text-signal-400" /> Use the picked subtitle
        </button>
      )}
      <textarea
        className={`${inputCls} h-20 resize-none`}
        dir="auto"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') void speak(true)
        }}
        placeholder="What should the voice say? Persian or English."
        maxLength={status?.max_chars ?? 4000}
        aria-label="Text to speak"
      />
      {status && (
        <Seg
          value={voice}
          onChange={setVoice}
          options={status.voices.map((v) => ({ id: v.id, label: `${v.name} · ${v.language === 'fa' ? 'فارسی' : 'English'}${v.installed ? '' : ' ↓'}`, title: v.installed ? 'Ready' : `Needs a ${v.size_mb} MB download` }))}
        />
      )}
      {mismatch && <p className="text-[10px] text-amber-300">This voice is {picked!.language === 'fa' ? 'Persian' : 'English'}, but the text looks {language === 'fa' ? 'Persian' : 'English'}. Pick a matching voice.</p>}
      <Slider label="Pace" value={`${speed.toFixed(2)}×`} min={0.6} max={1.6} step={0.05} v={speed} onChange={setSpeed} onReset={() => setSpeed(1)} />
      {picked && !picked.installed ? (
        <button onClick={() => void download()} disabled={!!picked.download && picked.download.state !== 'error'} className={`${btn.soft} w-full py-2 text-xs flex items-center justify-center gap-1.5`}>
          {picked.download && picked.download.state !== 'error' ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4 text-signal-400" />}
          {picked.download && picked.download.state !== 'error' ? `Downloading… ${Math.round(picked.download.percent)}%` : `Download this voice (${picked.size_mb} MB, once)`}
        </button>
      ) : (
        <div className="grid grid-cols-[1fr_auto] gap-1.5">
          <button onClick={() => void speak(true)} disabled={busy || !text.trim() || !picked || !status?.engine} className={`${btn.primary} py-2 text-xs flex items-center justify-center gap-1.5`}>
            {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Mic2 className="w-4 h-4" />}
            {busy ? 'Speaking…' : caption ? 'Speak it at the subtitle' : 'Speak and add at the playhead'}
          </button>
          <button onClick={() => void speak(false)} disabled={busy || !text.trim() || !picked || !status?.engine} className={`${btn.soft} px-3 text-[11px]`} title="Only listen; nothing is added">Listen</button>
        </div>
      )}
      {picked?.download?.state === 'error' && <p className="text-[11px] text-rose-300" role="alert">{picked.download.error || 'The download failed'}</p>}
      {failed && <p className="text-[11px] text-rose-300" role="alert">{failed}</p>}
      {last && (
        <div className="space-y-1">
          <audio src={last.url} controls className="w-full h-8" aria-label="The spoken line" />
          <button onClick={() => void ctx.addSound(last).then(() => toast.success('Voice added'))} className={`${btn.soft} w-full py-1.5 text-[11px]`}>Add this one at the playhead ({last.duration.toFixed(1)} s)</button>
        </div>
      )}
    </Block>
  )
}
