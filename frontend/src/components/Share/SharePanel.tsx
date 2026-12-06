import React, { useCallback, useEffect, useState } from 'react'
import {
  Wifi,
  WifiOff,
  Lock,
  Unlock,
  Copy,
  Download,
  Trash2,
  Link2,
  RefreshCw,
  Share2,
  Film,
  Loader2,
  ShieldAlert,
  FolderOpen,
  Play,
} from 'lucide-react'
import { getJSON, postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { LinkFormatter } from './LinkFormatter'
import { PairPhone } from './PairPhone'
import { Qr } from './Qr'
import { copyPlain } from '../../lib/links'
import type { LinkRow } from '../../lib/links'

interface ShareStatus {
  lan_enabled: boolean
  pin_set: boolean
  is_owner: boolean
  urls: string[]
  mdns_url: string
  port: number
  firewall_hint: string
}

interface OutputFile {
  path: string
  name: string
  size_bytes: number
  modified: number
  url: string
  share_token: string | null
}

interface SharePanelProps {
  onOpenInEditor: (path: string) => void
}

const isVideo = (name: string) => /\.(mp4|webm|mov|mkv)$/i.test(name)
const isPicture = (name: string) => /\.(png|jpe?g|gif|webp)$/i.test(name)

/** Finished files shown at first; "Show more" adds this many each time. */
const PAGE = 24

/**
 * One finished file's preview. A video shows its first frame as a still picture until Play is pressed, and the pictures load
 * only when they come near the screen: a player per file would open a decoder and fetch the file for every finished video at the
 * same moment, however many there are.
 */
const FilePreview: React.FC<{ file: OutputFile }> = ({ file }) => {
  const [playing, setPlaying] = useState(false)
  if (isPicture(file.name)) return <img src={file.url} alt={file.name} loading="lazy" decoding="async" className="w-full h-full object-contain" />
  if (playing) {
    return isVideo(file.name) ? (
      <video src={file.url} controls autoPlay className="w-full h-full object-contain" />
    ) : (
      <audio src={file.url} controls autoPlay className="w-11/12" />
    )
  }
  return (
    <button onClick={() => setPlaying(true)} className="relative w-full h-full flex items-center justify-center group" aria-label={`Play ${file.name}`}>
      {isVideo(file.name) && (
        <img src={`/api/media/thumb?path=${encodeURIComponent(file.path)}&t=0&height=240`} alt="" loading="lazy" decoding="async" className="absolute inset-0 w-full h-full object-contain" />
      )}
      <span className="relative w-9 h-9 rounded-full bg-black/60 ring-1 ring-white/20 flex items-center justify-center group-hover:bg-signal-600 transition">
        <Play className="w-4 h-4 text-white fill-white ml-0.5" />
      </span>
    </button>
  )
}

/**
 * Share tab: open the studio to the family over the home Wi-Fi, create watch
 * links for finished videos, and format links for Telegram.
 */
export const SharePanel: React.FC<SharePanelProps> = ({ onOpenInEditor }) => {
  const [status, setStatus] = useState<ShareStatus | null>(null)
  const [outputs, setOutputs] = useState<OutputFile[]>([])
  const [pin, setPin] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [seed, setSeed] = useState<LinkRow | null>(null)
  const [shown, setShown] = useState(PAGE)

  const refresh = useCallback(async () => {
    try {
      const [s, o] = await Promise.all([getJSON<ShareStatus>('/api/share/status'), getJSON<OutputFile[]>('/api/outputs')])
      setStatus(s)
      setOutputs(o)
    } catch (err) {
      toast.error(`Could not load sharing info: ${err instanceof Error ? err.message : err}`)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  // Reuse the address this page was opened at when it is one of the studio's LAN addresses (a link copied on
  // the laptop must open on a phone); otherwise take the first advertised one.
  const base = status?.urls.find((u) => u.includes(window.location.hostname)) || status?.urls[0] || window.location.origin
  const watchUrl = (token: string) => `${base}/watch/${token}`

  const saveSettings = async (body: Record<string, unknown>, msg: string) => {
    setBusy('settings')
    try {
      const s = await postJSON<ShareStatus>('/api/share/settings', body)
      setStatus(s)
      toast.success(msg)
    } catch (err) {
      toast.error(`${err instanceof Error ? err.message : err}`)
    } finally {
      setBusy(null)
    }
  }

  const makeLink = async (f: OutputFile): Promise<string | null> => {
    if (f.share_token) return watchUrl(f.share_token)
    setBusy(f.path)
    try {
      const res = await postJSON<{ token: string }>('/api/share/create', { path: f.path, title: f.name })
      setOutputs((list) => list.map((x) => (x.path === f.path ? { ...x, share_token: res.token } : x)))
      if (status && !status.lan_enabled) toast.info('Home Wi-Fi sharing is off — turn it on above so other devices can open this link')
      return watchUrl(res.token)
    } catch (err) {
      toast.error(`${err instanceof Error ? err.message : err}`)
      return null
    } finally {
      setBusy(null)
    }
  }

  const removeLink = async (f: OutputFile) => {
    if (!f.share_token) return
    try {
      const res = await fetch(`/api/share/${f.share_token}`, { method: 'DELETE' })
      if (!res.ok) {
        toast.error('Could not remove the link — it is still live')
        return
      }
      setOutputs((list) => list.map((x) => (x.path === f.path ? { ...x, share_token: null } : x)))
      toast.info('Share link removed')
    } catch {
      toast.error('Could not remove the link')
    }
  }

  const deleteFile = async (f: OutputFile) => {
    if (!window.confirm(`Delete ${f.name} from the output folder? This cannot be undone.`)) return
    const res = await fetch(`/api/outputs/${encodeURIComponent(f.name)}`, { method: 'DELETE' })
    if (res.ok) {
      setOutputs((list) => list.filter((x) => x.path !== f.path))
      toast.success('Deleted')
    } else {
      toast.error('Could not delete the file')
    }
  }

  const owner = status?.is_owner ?? false

  return (
    <div className="panel-in flex-1 overflow-y-auto p-4 md:p-6">
      <div className="max-w-5xl mx-auto grid gap-4 lg:grid-cols-[1fr_1fr] [&>*]:min-w-0">
        {/* One code, one scan: a phone in the studio */}
        <div className="lg:col-span-2 [&>*]:min-w-0">
          <PairPhone owner={owner} onOpenInEditor={onOpenInEditor} />
        </div>

        {/* Home network */}
        <div className="rounded-2xl border border-ink-800 bg-ink-925 p-4 space-y-3">
          <div className="flex items-center gap-2">
            {status?.lan_enabled ? <Wifi className="w-5 h-5 text-emerald-400" /> : <WifiOff className="w-5 h-5 text-ink-500" />}
            <div className="flex-1">
              <h2 className="h-title">Share on home Wi-Fi</h2>
              <p className="text-[11px] text-ink-400">Family phones and laptops on the same network can open the editor.</p>
            </div>
            <button onClick={refresh} className="text-ink-500 hover:text-white" title="Refresh">
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>

          {owner ? (
            <button
              onClick={() => saveSettings({ lan_enabled: !status?.lan_enabled }, status?.lan_enabled ? 'Sharing turned off' : 'Sharing is on')}
              disabled={busy === 'settings' || !status}
              className={`w-full py-2.5 rounded-xl text-sm font-bold transition flex items-center justify-center gap-2 ${
                status?.lan_enabled ? 'bg-emerald-600 hover:bg-emerald-500 text-white' : 'bg-ink-800 hover:bg-ink-700 text-ink-200'
              }`}
            >
              {busy === 'settings' && <Loader2 className="w-4 h-4 animate-spin" />}
              {status?.lan_enabled ? 'Sharing is ON — tap to turn off' : 'Turn on sharing'}
            </button>
          ) : (
            <p className="text-[11px] text-emerald-300">You are connected from another device on the home network.</p>
          )}

          {status?.lan_enabled && (
            <div className="flex flex-col sm:flex-row gap-3 items-center">
              <Qr text={status.urls[0] || status.mdns_url} size={144} />
              <div className="flex-1 min-w-0 space-y-1.5 w-full">
                <p className="text-[11px] text-ink-400">Scan the code with a phone camera, or type:</p>
                {[...status.urls, status.mdns_url].map((u) => (
                  <div key={u} className="flex items-center gap-1.5">
                    <code className="flex-1 min-w-0 text-[12px] text-ink-300 bg-ink-950 rounded px-2 py-1 truncate">{u}</code>
                    <button
                      onClick={() => copyPlain(u).then((ok) => (ok ? toast.success('Address copied') : toast.error('Copy blocked')))}
                      className="p-1.5 rounded bg-ink-800 text-ink-300 hover:text-white"
                      aria-label="Copy address"
                    >
                      <Copy className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
                <p className="text-[10px] text-ink-500">The “.local” name keeps working if the laptop's IP changes (iPhone, Mac, Linux, newer Android).</p>
              </div>
            </div>
          )}

          {owner && (
            <div className="rounded-xl border border-ink-800 p-3 space-y-2">
              <div className="flex items-center gap-2 text-[12px] font-semibold text-ink-200">
                {status?.pin_set ? <Lock className="w-4 h-4 text-amber-400" /> : <Unlock className="w-4 h-4 text-ink-500" />}
                Family PIN {status?.pin_set ? '(on)' : '(off — anyone on the Wi-Fi can open it)'}
              </div>
              <div className="flex gap-1.5">
                <input
                  value={pin}
                  onChange={(e) => setPin(e.target.value)}
                  type="password"
                  inputMode="numeric"
                  placeholder={status?.pin_set ? 'New PIN' : 'Choose a PIN (4+ characters)'}
                  className="flex-1 min-w-0 bg-ink-800 border-0 rounded-lg px-2 py-1.5 text-xs"
                />
                <button
                  onClick={() => {
                    if (pin.trim().length < 4) {
                      toast.error('Use at least 4 characters')
                      return
                    }
                    void saveSettings({ pin }, 'PIN saved — family devices will be asked for it once')
                    setPin('')
                  }}
                  className="px-3 rounded-lg bg-signal-600 hover:bg-signal-500 text-xs font-semibold text-white"
                >
                  Save
                </button>
                {status?.pin_set && (
                  <button onClick={() => saveSettings({ clear_pin: true }, 'PIN removed')} className="px-2 rounded-lg bg-ink-800 text-xs text-ink-300 hover:text-white">
                    Remove
                  </button>
                )}
              </div>
              <p className="text-[10px] text-ink-500">
                Guests can only see files inside the studio (uploads and exports) — never the rest of this laptop. Watch links work without the PIN.
              </p>
            </div>
          )}

          {owner && status?.lan_enabled && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-3 text-[11px] text-amber-100 space-y-1.5">
              <div className="flex items-center gap-1.5 font-semibold">
                <ShieldAlert className="w-4 h-4" /> Can't connect from a phone?
              </div>
              <p className="text-amber-100/80">This laptop's firewall (ufw) blocks new ports. Allow the studio once in a terminal:</p>
              <code className="block bg-ink-950 rounded px-2 py-1 text-amber-200 font-mono break-all">{status.firewall_hint}</code>
              <p className="text-amber-100/70">Also make sure both devices are on the same Wi-Fi (not a guest network).</p>
            </div>
          )}
        </div>

        {/* Link formatter */}
        <LinkFormatter seed={seed} />

        {/* Exports */}
        <div className="rounded-2xl border border-ink-800 bg-ink-925 p-4 lg:col-span-2">
          <div className="flex items-center gap-2 mb-3">
            <Film className="w-5 h-5 text-signal-400" />
            <h2 className="h-title flex-1">Finished videos ({outputs.length})</h2>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {outputs.slice(0, shown).map((f) => (
              <div key={f.path} className="rounded-xl border border-ink-800 bg-ink-950 overflow-hidden flex flex-col">
                <div className="aspect-video bg-black flex items-center justify-center">
                  <FilePreview file={f} />
                </div>
                <div className="p-2 space-y-1.5 flex-1 flex flex-col">
                  <div className="text-[11px] text-ink-200 truncate" title={f.name}>
                    {f.name}
                  </div>
                  <div className="text-[10px] text-ink-500 font-mono">
                    {(f.size_bytes / 1048576).toFixed(1)} MB · {new Date(f.modified * 1000).toLocaleString()}
                  </div>
                  {f.share_token && (
                    <code className="text-[10px] text-ink-300 bg-ink-850 rounded px-1.5 py-0.5 truncate">{watchUrl(f.share_token)}</code>
                  )}
                  <div className="grid grid-cols-2 gap-1 mt-auto pt-1">
                    <button
                      onClick={async () => {
                        const link = await makeLink(f)
                        if (link) {
                          const ok = await copyPlain(link)
                          if (ok) toast.success('Watch link copied')
                          else toast.info(link)
                        }
                      }}
                      disabled={busy === f.path}
                      className="py-1 rounded bg-signal-600 hover:bg-signal-500 text-[10px] font-semibold text-white flex items-center justify-center gap-1"
                    >
                      {busy === f.path ? <Loader2 className="w-3 h-3 animate-spin" /> : <Share2 className="w-3 h-3" />}
                      {f.share_token ? 'Copy link' : 'Share link'}
                    </button>
                    <button
                      onClick={async () => {
                        const link = await makeLink(f)
                        if (link) {
                          setSeed({ text: '🎬 ' + f.name.replace(/\.[^.]+$/, '').replace(/_/g, ' '), url: link })
                          toast.info('Link ready in the formatter above')
                        }
                      }}
                      className="py-1 rounded bg-ink-600/80 hover:bg-signal-500 text-[10px] font-semibold text-white flex items-center justify-center gap-1"
                    >
                      <Link2 className="w-3 h-3" /> For Telegram
                    </button>
                    <a href={f.url} download={f.name} className="py-1 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200 flex items-center justify-center gap-1">
                      <Download className="w-3 h-3" /> Download
                    </a>
                    {isVideo(f.name) ? (
                      <button onClick={() => onOpenInEditor(f.path)} className="py-1 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200 flex items-center justify-center gap-1">
                        <FolderOpen className="w-3 h-3" /> Edit again
                      </button>
                    ) : (
                      <span />
                    )}
                    {owner && f.share_token && (
                      <button onClick={() => removeLink(f)} className="py-1 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-400 flex items-center justify-center gap-1">
                        <Link2 className="w-3 h-3" /> Unshare
                      </button>
                    )}
                    {owner && (
                      <button onClick={() => deleteFile(f)} className="py-1 rounded bg-ink-800 hover:bg-rose-900 text-[10px] text-rose-300 flex items-center justify-center gap-1">
                        <Trash2 className="w-3 h-3" /> Delete
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
          {outputs.length > shown && (
            <button onClick={() => setShown((n) => n + PAGE)} className="mt-3 w-full py-2 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] font-semibold text-ink-200">
              Show more ({outputs.length - shown} more)
            </button>
          )}
          {outputs.length === 0 && <p className="text-[12px] text-ink-500">Exports from the Edit tab and the Export button appear here.</p>}
          {!status?.lan_enabled && outputs.length > 0 && (
            <p className="text-[10px] text-amber-300/80 mt-3">Watch links only open for others while “Share on home Wi-Fi” is on.</p>
          )}
        </div>
      </div>
    </div>
  )
}
