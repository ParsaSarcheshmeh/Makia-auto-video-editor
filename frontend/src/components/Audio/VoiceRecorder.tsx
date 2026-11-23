import React, { useEffect, useRef, useState } from 'react'
import { Mic, Square, X } from 'lucide-react'
import { uploadFile } from '../../lib/api'

/**
 * A small recorder for a voice-over. It records from the microphone while the person talks, then hands back the
 * uploaded file; the app puts it on the timeline at the second where recording began.
 */
export const VoiceRecorder: React.FC<{
  startAt: number
  onDone: (file: { path: string; url: string; name: string; seconds: number }, startAt: number) => void
  onClose: () => void
}> = ({ startAt, onDone, onClose }) => {
  const [state, setState] = useState<'ready' | 'recording' | 'saving' | 'error'>('ready')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState('')
  const recorder = useRef<MediaRecorder | null>(null)
  const stream = useRef<MediaStream | null>(null)
  const chunks = useRef<Blob[]>([])
  const began = useRef(0)

  useEffect(() => {
    if (state !== 'recording') return
    const timer = window.setInterval(() => setSeconds((Date.now() - began.current) / 1000), 100)
    return () => window.clearInterval(timer)
  }, [state])

  useEffect(
    () => () => {
      recorder.current?.state === 'recording' && recorder.current.stop()
      stream.current?.getTracks().forEach((t) => t.stop())
    },
    [],
  )

  const start = async () => {
    try {
      const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
      stream.current = media
      const rec = new MediaRecorder(media)
      recorder.current = rec
      chunks.current = []
      rec.ondataavailable = (e) => e.data.size > 0 && chunks.current.push(e.data)
      rec.onstop = async () => {
        media.getTracks().forEach((t) => t.stop())
        const length = (Date.now() - began.current) / 1000
        setState('saving')
        try {
          const blob = new Blob(chunks.current, { type: rec.mimeType || 'audio/webm' })
          const up = await uploadFile(blob, `voice_${Date.now()}.webm`)
          onDone({ path: up.file_path, url: `/api/media/stream?path=${encodeURIComponent(up.file_path)}`, name: 'Voice-over', seconds: length }, startAt)
          onClose()
        } catch (e) {
          setError(e instanceof Error ? e.message : 'Could not save the recording')
          setState('error')
        }
      }
      began.current = Date.now()
      rec.start()
      setState('recording')
    } catch {
      setError('The microphone is not available. Allow it in the browser and try again.')
      setState('error')
    }
  }

  return (
    <div className="fixed bottom-6 right-6 z-[60] w-72 glass modal-pop rounded-2xl p-4" role="dialog" aria-label="Record a voice-over">
      <div className="flex items-center mb-2">
        <h3 className="h-title flex-1">Record a voice-over</h3>
        <button onClick={onClose} className="p-1 text-ink-400 hover:text-white" aria-label="Close"><X className="w-4 h-4" /></button>
      </div>
      <p className="text-[11px] text-ink-400 mb-3">It starts at {startAt.toFixed(1)} s on the timeline. Wear headphones so the video's sound is not picked up.</p>
      {state === 'error' && <p className="text-[11px] text-rose-300 mb-2" role="alert">{error}</p>}
      <div className="flex items-center gap-3">
        {state !== 'recording' ? (
          <button onClick={() => void start()} disabled={state === 'saving'} className="flex-1 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
            <Mic className="w-4 h-4" /> {state === 'saving' ? 'Saving…' : 'Start recording'}
          </button>
        ) : (
          <button onClick={() => recorder.current?.stop()} className="flex-1 py-2 rounded-lg bg-ink-700 hover:bg-ink-600 text-white text-xs font-bold flex items-center justify-center gap-1.5">
            <Square className="w-4 h-4 fill-current text-rose-400" /> Stop · {seconds.toFixed(1)} s
          </button>
        )}
      </div>
    </div>
  )
}
