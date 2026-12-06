import React, { useCallback, useEffect, useRef, useState } from 'react'
import { copyPlain } from '../lib/links'
import {
  Camera,
  Check,
  CheckCircle2,
  Download,
  Film,
  Image as ImageIcon,
  Loader2,
  Play,
  RefreshCw,
  Share2,
  Smartphone,
  Unplug,
  UploadCloud,
  WifiOff,
  X,
} from 'lucide-react'

/** What `/api/pair/hello` says about this phone. */
interface Hello {
  paired: boolean
  phone?: { id: string; name: string; ip: string; paired: number; seen: number; files?: number }
  studio?: { lan_enabled: boolean; outputs: number }
}

/** One finished file from `/api/outputs`. */
interface OutputFile {
  path: string
  name: string
  size_bytes: number
  modified: number
  url: string
  share_token: string | null
}

type Sent = {
  id: string
  name: string
  progress: number
  status: 'sending' | 'done' | 'error'
  error?: string
  preview?: string
  path?: string
}

const isVideo = (name: string) => /\.(mp4|webm|mov|mkv|m4v|avi)$/i.test(name)
const isPicture = (name: string) => /\.(png|jpe?g|gif|webp)$/i.test(name)
const megabytes = (bytes: number) => `${(bytes / 1048576).toFixed(bytes > 104857600 ? 0 : 1)} MB`

const thumbnail = (path: string) => `/api/media/thumb?path=${encodeURIComponent(path)}&t=0&height=240`
const stream = (path: string) => `/api/media/stream?path=${encodeURIComponent(path)}`

/** POST one file to `/api/pair/send`, reporting how much of it has gone. */
function sendFile(file: File, onProgress: (share: number) => void): Promise<{ file_path: string; file_name: string }> {
  return new Promise((resolve, reject) => {
    const body = new FormData()
    body.append('file', file, file.name || 'clip.mp4')
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/pair/send')
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total)
    }
    xhr.onload = () => {
      let data: { detail?: unknown; file_path?: string; file_name?: string } = {}
      try {
        data = JSON.parse(xhr.responseText)
      } catch {
        /* an empty or cut-off answer */
      }
      if (xhr.status >= 200 && xhr.status < 300 && data.file_path) {
        resolve({ file_path: data.file_path, file_name: data.file_name || file.name })
      } else {
        const detail = typeof data.detail === 'string' ? data.detail : `The studio refused the file (${xhr.status})`
        reject(new Error(detail))
      }
    }
    xhr.onerror = () => reject(new Error('The connection to the studio dropped'))
    xhr.send(body)
  })
}

/**
 * The studio on a phone: what a paired phone is for.
 *
 * Send a clip or a photo from the camera roll (or straight from the camera) into the editor's uploads, and watch the
 * finished videos without opening a laptop. Everything here is the ordinary guest API — the pairing only replaced the
 * typing: the phone already carries the cookie a family login would have set.
 */
export const PhoneApp: React.FC = () => {
  const [hello, setHello] = useState<Hello | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const [outputs, setOutputs] = useState<OutputFile[]>([])
  const [sent, setSent] = useState<Sent[]>([])
  const [playing, setPlaying] = useState<OutputFile | null>(null)
  const [showAll, setShowAll] = useState(false)
  const [outputsError, setOutputsError] = useState('')
  const [linkCopied, setLinkCopied] = useState(false)
  const [welcome, setWelcome] = useState(() => new URLSearchParams(window.location.search).has('pair'))
  const [dragging, setDragging] = useState(false)
  const previews = useRef<string[]>([])
  const library = useRef<HTMLInputElement>(null)
  const camera = useRef<HTMLInputElement>(null)

  const loadOutputs = useCallback(async () => {
    try {
      const res = await fetch('/api/outputs')
      if (!res.ok) {
        setOutputsError('The studio answered instead of the video list. Sign in again or try once more below.')
        return
      }
      const list = await res.json()
      if (Array.isArray(list)) {
        setOutputs(list)
        setOutputsError('')
      }
    } catch {
      setOutputsError("Couldn't reach the studio just now. The list below may be out of date.")
    }
  }, [])

  const connect = useCallback(async () => {
    try {
      const res = await fetch('/api/pair/hello')
      if (res.status === 401 || res.status === 403) {
        setHello({ paired: false })
        setFailed(null)
        return
      }
      const data: Hello = await res.json()
      setHello(data)
      setFailed(null)
      if (data.paired) void loadOutputs()
    } catch {
      setFailed("Couldn't reach the studio. Is the computer still on, and on the same Wi-Fi?")
    }
  }, [loadOutputs])

  useEffect(() => {
    void connect()
    // The heartbeat is what the laptop reads as "connected now"; it also notices the studio going away.
    const beat = window.setInterval(() => void connect(), 20000)
    return () => window.clearInterval(beat)
  }, [connect])

  useEffect(() => () => previews.current.forEach((url) => URL.revokeObjectURL(url)), [])

  const addFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    const batch = Array.from(files)
    const rows: Sent[] = batch.map((file, i) => {
      const preview = file.type.startsWith('image/') || file.type.startsWith('video/') ? URL.createObjectURL(file) : undefined
      if (preview) previews.current.push(preview)
      return { id: `${Date.now()}-${i}`, name: file.name || 'clip', progress: 0, status: 'sending', preview }
    })
    setSent((list) => [...rows, ...list])
    for (let i = 0; i < batch.length; i += 1) {
      const row = rows[i]
      try {
        const saved = await sendFile(batch[i], (share) =>
          setSent((list) => list.map((s) => (s.id === row.id ? { ...s, progress: share } : s))),
        )
        setSent((list) => list.map((s) => (s.id === row.id ? { ...s, status: 'done', progress: 1, path: saved.file_path } : s)))
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err)
        setSent((list) => list.map((s) => (s.id === row.id ? { ...s, status: 'error', error: message } : s)))
      }
    }
    void loadOutputs()
  }

  /** Copy a watch link for this file (minting it first when the studio has not shared it yet). */
  const copyShareLink = async (file: OutputFile) => {
    try {
      let token = file.share_token
      if (!token) {
        const res = await fetch('/api/share/create', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: file.path, title: file.name }),
        })
        const data = await res.json().catch(() => ({}))
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not make a share link')
        token = data.token as string
        setOutputs((list) => list.map((x) => (x.path === file.path ? { ...x, share_token: token } : x)))
        if (playing && playing.path === file.path) setPlaying({ ...file, share_token: token })
      }
      const link = `${window.location.origin}/watch/${token}`
      if (await copyPlain(link)) {
        setLinkCopied(true)
        window.setTimeout(() => setLinkCopied(false), 2000)
      }
    } catch {
      setOutputsError('Could not copy a share link just now.')
    }
  }

  const leave = async () => {
    if (!window.confirm('Disconnect this phone from the studio? You can pair again with a new QR code.')) return
    await fetch('/api/pair/leave', { method: 'POST' }).catch(() => undefined)
    setHello({ paired: false })
    setSent([])
    setOutputs([])
  }

  const dismissWelcome = () => {
    setWelcome(false)
    window.history.replaceState({}, '', window.location.pathname)
  }

  // ── Not paired (yet) ────────────────────────────────────────────────────
  if (!hello) {
    return (
      <Shell>
        <div className="flex-1 grid place-items-center px-6">
          <div className="text-center space-y-3">
            <Loader2 className="w-6 h-6 mx-auto animate-spin text-ink-500" />
            <p className="text-[13px] text-ink-400">Talking to your studio…</p>
            {failed && (
              <>
                <p className="text-[12px] text-rose-300 max-w-[260px] mx-auto">{failed}</p>
                <button onClick={() => void connect()} className="px-3 py-2 rounded-lg bg-ink-800 text-ink-100 text-xs font-semibold">
                  Try again
                </button>
              </>
            )}
          </div>
        </div>
      </Shell>
    )
  }

  if (!hello.paired) {
    return (
      <Shell>
        <div className="flex-1 grid place-items-center px-6 pb-16">
          <div className="text-center space-y-4 max-w-[300px]">
            <span className="w-16 h-16 mx-auto rounded-2xl bg-signal-600/15 ring-1 ring-signal-600/30 grid place-items-center">
              <WifiOff className="w-7 h-7 text-signal-300" />
            </span>
            <h1 className="text-lg font-semibold text-ink-50">Not connected</h1>
            <p className="text-[13px] text-ink-400 leading-relaxed">
              Open the studio on your computer, choose <b className="text-ink-200">Share</b>, and scan the QR code under{' '}
              <b className="text-ink-200">Pair with phone</b> with this phone's camera.
            </p>
            <button
              onClick={() => void connect()}
              className="w-full h-11 rounded-xl bg-signal-600 hover:bg-signal-500 text-white text-sm font-semibold flex items-center justify-center gap-2"
            >
              <RefreshCw className="w-4 h-4" /> Check again
            </button>
            <a href="/" className="w-full h-11 rounded-xl bg-ink-900 hover:bg-ink-850 ring-1 ring-ink-800 text-ink-100 text-sm font-semibold flex items-center justify-center">
              Open the full editor in this browser
            </a>
            <p className="text-[11px] text-ink-600 leading-relaxed">No pairing needed to look around — the studio may ask for the family PIN. Both devices need the same Wi-Fi.</p>
          </div>
        </div>
      </Shell>
    )
  }

  // ── Paired ──────────────────────────────────────────────────────────────
  const shown = showAll ? outputs : outputs.slice(0, 6)
  const done = sent.filter((s) => s.status === 'done').length

  return (
    <Shell>
      {welcome && (
        <div className="mx-4 mt-3 rounded-xl bg-emerald-500/10 ring-1 ring-emerald-500/25 px-3 py-2.5 flex items-start gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-300 shrink-0 mt-0.5" />
          <div className="flex-1 min-w-0">
            <p className="text-[12px] text-emerald-100 font-semibold">You're connected</p>
            <p className="text-[11px] text-emerald-100/70">Send a clip below, or watch what the studio has finished.</p>
          </div>
          <button onClick={dismissWelcome} aria-label="Close" className="text-emerald-200/70 hover:text-white">
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <main className="flex-1 overflow-y-auto px-4 pb-24 pt-4 space-y-5">
        {/* Send */}
        <section
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            void addFiles(e.dataTransfer.files)
          }}
          className={`rounded-2xl border p-4 transition ${dragging ? 'border-signal-500 bg-signal-600/10' : 'border-ink-800 bg-ink-925'}`}
        >
          <div className="flex items-center gap-2 mb-3">
            <UploadCloud className="w-5 h-5 text-signal-300" />
            <div className="flex-1">
              <h2 className="text-[14px] font-semibold text-ink-50">Send to the studio</h2>
              <p className="text-[11px] text-ink-400">Photos and videos land in the editor's uploads, ready to cut.</p>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={() => library.current?.click()}
              className="h-12 rounded-xl bg-signal-600 hover:bg-signal-500 text-white text-[13px] font-semibold flex items-center justify-center gap-2"
            >
              <ImageIcon className="w-4 h-4" /> Camera roll
            </button>
            <button
              onClick={() => camera.current?.click()}
              className="h-12 rounded-xl bg-ink-800 hover:bg-ink-750 text-ink-100 text-[13px] font-semibold flex items-center justify-center gap-2"
            >
              <Camera className="w-4 h-4 text-signal-300" /> Camera
            </button>
          </div>
          <input
            ref={library}
            type="file"
            accept="image/*,video/*"
            multiple
            hidden
            onChange={(e) => {
              void addFiles(e.target.files)
              e.target.value = ''
            }}
          />
          <input
            ref={camera}
            type="file"
            accept="image/*,video/*"
            capture="environment"
            hidden
            onChange={(e) => {
              void addFiles(e.target.files)
              e.target.value = ''
            }}
          />

          <p className="text-[10px] text-ink-500 mt-2.5">
            Any size the studio takes (up to 10 GB a file). Keep this page open until the bar finishes.
          </p>

          {sent.length > 0 && (
            <ul className="mt-3 space-y-2">
              {sent.map((item) => (
                <li key={item.id} className="flex items-center gap-2.5 rounded-xl bg-ink-950/70 ring-1 ring-ink-800 p-2">
                  <span className="w-10 h-10 rounded-lg bg-ink-900 overflow-hidden shrink-0 grid place-items-center">
                    {item.preview && isVideo(item.name) ? (
                      <video src={item.preview} muted playsInline className="w-full h-full object-cover" />
                    ) : item.preview ? (
                      <img src={item.preview} alt="" className="w-full h-full object-cover" />
                    ) : (
                      <Film className="w-4 h-4 text-ink-600" />
                    )}
                  </span>
                  <div className="min-w-0 flex-1">
                    <p className="text-[11px] text-ink-200 truncate">{item.name}</p>
                    {item.status === 'sending' && (
                      <div className="mt-1 h-1 rounded bg-ink-800 overflow-hidden">
                        <div className="h-full bg-signal-500 transition-[width]" style={{ width: `${Math.round(item.progress * 100)}%` }} />
                      </div>
                    )}
                    {item.status === 'done' && <p className="text-[10px] text-emerald-300">In your studio ✓</p>}
                    {item.status === 'error' && <p className="text-[10px] text-rose-300 truncate">{item.error}</p>}
                  </div>
                  {item.status === 'sending' ? (
                    <span className="text-[10px] text-ink-500 font-mono shrink-0">{Math.round(item.progress * 100)}%</span>
                  ) : item.status === 'done' ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  ) : (
                    <button
                      onClick={() => setSent((list) => list.filter((s) => s.id !== item.id))}
                      className="text-ink-500 hover:text-white shrink-0"
                      aria-label="Dismiss"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  )}
                </li>
              ))}
              {done > 0 && (
                <li className="text-[10px] text-ink-500 pt-0.5">
                  {done === 1 ? '1 file is' : `${done} files are`} in <span className="text-ink-300">uploads/</span> — open{' '}
                  <span className="text-ink-300">Upload</span> in the editor to place {done === 1 ? 'it' : 'them'}.
                </li>
              )}
            </ul>
          )}
        </section>

        {/* Finished videos */}
        <section className="space-y-2">
          <div className="flex items-center gap-2 px-0.5">
            <Film className="w-4 h-4 text-signal-300" />
            <h2 className="text-[14px] font-semibold text-ink-50 flex-1">
              Finished videos
              {outputs.length > 0 && <span className="text-ink-500 font-normal"> · {outputs.length}</span>}
            </h2>
            <button onClick={() => void loadOutputs()} className="text-ink-500 hover:text-white p-1" aria-label="Refresh">
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>

          {shown.length === 0 && outputsError ? (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-4 text-center space-y-2">
              <p className="text-[11px] text-rose-200">{outputsError}</p>
              <button onClick={() => void loadOutputs()} className="px-3 py-2 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-rose-100 text-[11px] font-semibold inline-flex items-center gap-1.5">
                <RefreshCw className="w-3.5 h-3.5" /> Try again
              </button>
            </div>
          ) : shown.length === 0 ? (
            <p className="rounded-xl border border-dashed border-ink-800 px-3 py-6 text-center text-[11px] text-ink-500">
              Nothing exported yet. Renders you make on the computer show up here.
            </p>
          ) : (
            <ul className="grid grid-cols-2 gap-2">
              {shown.map((file) => (
                <li key={file.path} className="rounded-xl overflow-hidden bg-ink-925 ring-1 ring-ink-800">
                  <button
                    onClick={() => setPlaying(file)}
                    className="relative block w-full aspect-video bg-black"
                    aria-label={`Play ${file.name}`}
                  >
                    {isPicture(file.name) ? (
                      <img src={file.url} alt="" loading="lazy" className="w-full h-full object-cover" />
                    ) : (
                      <img src={thumbnail(file.path)} alt="" loading="lazy" className="w-full h-full object-cover opacity-90" />
                    )}
                    <span className="absolute inset-0 grid place-items-center">
                      <span className="w-8 h-8 rounded-full bg-black/55 ring-1 ring-white/25 grid place-items-center">
                        {isVideo(file.name) ? (
                          <Play className="w-3.5 h-3.5 text-white fill-white ml-0.5" />
                        ) : (
                          <ImageIcon className="w-3.5 h-3.5 text-white" />
                        )}
                      </span>
                    </span>
                  </button>
                  <div className="p-2">
                    <p className="text-[10px] text-ink-200 truncate" title={file.name}>
                      {file.name}
                    </p>
                    <p className="text-[9px] text-ink-500 font-mono">{megabytes(file.size_bytes)}</p>
                  </div>
                </li>
              ))}
            </ul>
          )}

          {outputs.length > shown.length && (
            <button
              onClick={() => setShowAll(true)}
              className="w-full h-9 rounded-lg bg-ink-900 hover:bg-ink-850 text-[11px] font-semibold text-ink-300"
            >
              Show all {outputs.length}
            </button>
          )}
        </section>

        <footer className="pt-2 pb-6 text-center space-y-2">
          <button
            onClick={() => void leave()}
            className="text-[11px] text-ink-500 hover:text-rose-300 inline-flex items-center gap-1.5"
          >
            <Unplug className="w-3 h-3" /> Disconnect this phone
          </button>
          <p className="text-[10px] text-ink-700">
            {hello.phone?.name} · {hello.studio?.outputs ?? outputs.length} files in the studio
          </p>
        </footer>
      </main>

      {playing && (
        <div className="fixed inset-0 z-50 bg-black/95 flex flex-col">
          <div className="flex items-center gap-2 p-3 pt-[max(0.75rem,env(safe-area-inset-top))]">
            <p className="text-[11px] text-ink-300 truncate flex-1">{playing.name}</p>
            <button onClick={() => void copyShareLink(playing)} className="p-2 text-ink-300 hover:text-white" aria-label={linkCopied ? 'Share link copied' : 'Copy share link'} title={linkCopied ? 'Copied' : 'Copy a link anyone on this Wi-Fi can open'}>
              {linkCopied ? <Check className="w-4 h-4 text-emerald-300" /> : <Share2 className="w-4 h-4" />}
            </button>
            <a href={`${playing.url}?download=1`} download={playing.name} className="p-2 text-ink-300 hover:text-white" aria-label="Download">
              <Download className="w-4 h-4" />
            </a>
            <button onClick={() => setPlaying(null)} className="p-2 text-ink-300 hover:text-white" aria-label="Close">
              <X className="w-5 h-5" />
            </button>
          </div>
          <div className="flex-1 grid place-items-center px-2 pb-6">
            {isPicture(playing.name) ? (
              <img src={playing.url} alt={playing.name} className="max-w-full max-h-full object-contain rounded-lg" />
            ) : isVideo(playing.name) ? (
              <video src={stream(playing.path)} controls autoPlay playsInline className="max-w-full max-h-full rounded-lg bg-black" />
            ) : (
              <audio src={stream(playing.path)} controls autoPlay className="w-full" />
            )}
          </div>
        </div>
      )}
    </Shell>
  )
}

/** The page frame: the studio's mark, the phone's name and whether the studio is answering. */
const Shell: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="min-h-[100dvh] flex flex-col bg-ink-950 text-ink-100">
    <header className="sticky top-0 z-20 chrome-bar border-b border-ink-800 px-4 h-14 flex items-center gap-2.5 pt-[env(safe-area-inset-top)]">
      <span className="w-7 h-7 rounded-lg bg-ink-800 ring-1 ring-ink-700 grid place-items-center shrink-0">
        <Smartphone className="w-3.5 h-3.5 text-signal-300" />
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-[13px] font-bold leading-tight text-ink-50">
          Makia<span className="text-signal-300">-auto</span>-video-editor
        </p>
        <p className="text-[10px] text-ink-500 leading-tight">the studio, on your phone</p>
      </div>
    </header>
    {children}
  </div>
)
