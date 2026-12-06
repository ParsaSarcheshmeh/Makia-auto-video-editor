import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Check, Copy, Loader2, RefreshCw, Send, ShieldCheck, Smartphone, Sparkles, Unplug, Wifi } from 'lucide-react'
import { getJSON, postJSON } from '../../lib/api'
import { copyPlain } from '../../lib/links'
import { ago } from '../../lib/relative'
import { toast } from '../../lib/toast'
import { Qr } from './Qr'

/** One phone the studio has seen, as `/api/pair/state` describes it. */
export interface PairedPhone {
  id: string
  name: string
  ip: string
  paired: number
  seen: number
  online: boolean
  files?: number
}

interface PairingState {
  lan_enabled: boolean
  pin_set: boolean
  urls: string[]
  port: number
  phones: PairedPhone[]
  online: boolean
  last_send: { name: string; path: string; from: string; at: number; id: string } | null
  code_ttl: number
}

/** `GET /api/pair/app`: the Android app's HTTPS origin, token, and optional pinned certificate hash. */
export interface AppCode {
  available: boolean
  origin?: string
  token?: string
  pin?: string
  payload?: string
  full_ui?: boolean
  reason?: string
}

/** `POST /api/pair/start`: a fresh code and the address that goes in it. */
export interface PairCode {
  token: string
  url: string
  urls: string[]
  mdns_url: string
  port: number
  reachable: boolean
  expires_in: number
  pairing: PairingState
}

const clock = (ms: number) => {
  const total = Math.max(0, Math.round(ms / 1000))
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

interface PairPhoneProps {
  /** Only the laptop can make codes; a guest's Share tab shows nothing here. */
  owner: boolean
  /** Opens a file the phone sent in the editor. */
  onOpenInEditor?: (path: string) => void
}

/**
 * Share tab's first card: one QR code, scanned by a phone's camera, and the phone is connected — no address to type, no
 * PIN (the code *is* the permission, good for ten minutes and only on this screen). The same card lists the phones that
 * already scanned, says which one is on right now, and shows the last thing one of them sent over.
 *
 * The code is made as the card appears: the Share tab is reached by pressing "Pair with phone" in the header, so that one
 * press is the whole flow. It refreshes itself when it runs out, and "New code" replaces it early (a code someone else
 * photographed stops working at the end of its ten minutes either way).
 */
export const PairPhone: React.FC<PairPhoneProps> = ({ owner, onOpenInEditor }) => {
  const [code, setCode] = useState<PairCode | null>(null)
  const [state, setState] = useState<PairingState | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [left, setLeft] = useState(0)
  const [, setTick] = useState(0)
  const [copied, setCopied] = useState(false)
  const [joined, setJoined] = useState<string | null>(null)
  const [app, setApp] = useState<AppCode | null>(null)
  const [target, setTarget] = useState<'app' | 'browser' | null>(null)
  const startedAt = useRef(0)
  const seenOnline = useRef<Set<string>>(new Set())

  const loadState = useCallback(async () => {
    try {
      setState(await getJSON<PairingState>('/api/pair/state'))
      setError(null)
    } catch (err) {
      // The laptop is the owner, so this only fails when the server is older than the page. Say so once, quietly.
      setError(err instanceof Error ? err.message : String(err))
    }
  }, [])

  const makeCode = useCallback(async () => {
    setBusy(true)
    try {
      const fresh = await postJSON<PairCode>('/api/pair/start', {})
      setCode(fresh)
      setState(fresh.pairing)
      startedAt.current = Date.now()
      setLeft(fresh.expires_in * 1000)
      setError(null)
      getJSON<AppCode>('/api/pair/app').then(setApp).catch(() => undefined)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    if (!owner) return
    void makeCode()
    getJSON<AppCode>('/api/pair/app')
      .then(setApp)
      .catch(() => setApp({ available: false, reason: 'The studio could not say how the app should pair.' }))
    const poll = window.setInterval(() => void loadState(), 4000)
    return () => window.clearInterval(poll)
  }, [owner, makeCode, loadState])

  // Countdown, and a fresh code once the old one is no good. A phone that is already connected does not need a code on
  // screen, so nothing is made until someone comes back for it.
  useEffect(() => {
    if (!code) return
    const tick = window.setInterval(() => {
      const ms = Math.max(0, code.expires_in * 1000 - (Date.now() - startedAt.current))
      setLeft(ms)
      if (ms === 0 && !state?.online) void makeCode()
    }, 1000)
    return () => window.clearInterval(tick)
  }, [code, state?.online, makeCode])

  // "2 min ago" stays true without a reload.
  useEffect(() => {
    const tick = window.setInterval(() => setTick((n) => n + 1), 15000)
    return () => window.clearInterval(tick)
  }, [])

  // A phone that was not connected a moment ago: say its name, once.
  useEffect(() => {
    if (!state) return
    for (const phone of state.phones) {
      if (phone.online && !seenOnline.current.has(phone.id)) {
        seenOnline.current.add(phone.id)
        setJoined(phone.id)
        toast.success(`${phone.name} is connected to the studio`)
      }
    }
  }, [state])

  const copy = async () => {
    if (!code) return
    const ok = await copyPlain(code.url)
    if (ok) {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
      toast.success('Pairing address copied')
    } else {
      toast.error('Copy blocked by the browser')
    }
  }

  const forget = async () => {
    if (!window.confirm('Sign every phone and family device out? They will each need to scan a new code.')) return
    setBusy(true)
    try {
      const next = await postJSON<PairingState>('/api/pair/forget', {})
      setState(next)
      seenOnline.current.clear()
      setJoined(null)
      toast.success('Every phone is signed out')
      await makeCode()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  if (!owner) return null

  // A laptop can be on several networks at once (Wi-Fi, a hotspot, a cable): the code carries the one traffic leaves by,
  // and the others are one tap away for a phone that turns out to be on a different one.
  const others = (code?.urls ?? []).filter((base) => !code?.url.startsWith(`${base}/`))

  const showing = target ?? (app?.available ? 'app' : 'browser')
  const last = state?.last_send ?? null
  const phones = state?.phones ?? []
  const online = phones.filter((p) => p.online)

  return (
    <div className="rounded-2xl border border-ink-800 bg-ink-925 overflow-hidden">
      <div className="flex flex-col lg:flex-row">
        {/* The words */}
        <div className="flex-1 min-w-0 p-5 lg:p-6 space-y-4">
          <div className="flex items-start gap-3">
            <span className="mt-0.5 w-10 h-10 rounded-xl bg-signal-600/15 ring-1 ring-signal-600/30 grid place-items-center shrink-0">
              <Smartphone className="w-5 h-5 text-signal-300" />
            </span>
            <div className="flex-1 min-w-0">
              <h2 className="h-title flex items-center gap-2">
                Pair with phone
                {online.length > 0 && (
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px] font-semibold flex items-center gap-1">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                    {online.length === 1 ? 'connected' : `${online.length} connected`}
                  </span>
                )}
              </h2>
              <p className="text-[12px] text-ink-400 mt-0.5">
                Either phone pairs by scanning: Makia Auto Video Mobile opens filled in, or the studio opens in the phone's
                browser. Nothing to type.
              </p>
            </div>
          </div>

          <ol className="flex flex-wrap gap-x-5 gap-y-2 text-[12px] text-ink-300">
            <li className="flex items-center gap-1.5">
              <span className="w-5 h-5 rounded-full bg-ink-800 text-ink-300 text-[10px] font-bold grid place-items-center">1</span>
              Open the camera
            </li>
            <li className="flex items-center gap-1.5">
              <span className="w-5 h-5 rounded-full bg-ink-800 text-ink-300 text-[10px] font-bold grid place-items-center">2</span>
              Scan the code
            </li>
            <li className="flex items-center gap-1.5">
              <span className="w-5 h-5 rounded-full bg-ink-800 text-ink-300 text-[10px] font-bold grid place-items-center">3</span>
              Send clips, watch renders
            </li>
          </ol>

          {error && (
            <p className="text-[11px] text-rose-300 bg-rose-500/10 ring-1 ring-rose-500/20 rounded-lg px-2.5 py-2">
              {error} — restart the studio so the pairing endpoint is there.
            </p>
          )}

          {phones.length > 0 ? (
            <div className="rounded-xl border border-ink-800 bg-ink-950/60 divide-y divide-ink-800/70">
              {phones
                .slice()
                .sort((a, b) => b.seen - a.seen)
                .map((phone) => (
                  <div key={phone.id} className="flex items-center gap-2.5 px-3 py-2">
                    <span className={`w-2 h-2 rounded-full shrink-0 ${phone.online ? 'bg-emerald-400' : 'bg-ink-600'}`} />
                    <span className={`text-[12px] font-medium truncate ${joined === phone.id ? 'text-emerald-300' : 'text-ink-200'}`}>
                      {phone.name}
                    </span>
                    <span className="text-[10px] text-ink-500 truncate">{phone.ip}</span>
                    <span className="ml-auto text-[10px] text-ink-500 shrink-0">
                      {phone.online ? 'connected now' : `seen ${ago(phone.seen)}`}
                    </span>
                  </div>
                ))}
            </div>
          ) : (
            <p className="text-[11px] text-ink-500 flex items-center gap-1.5">
              <Wifi className="w-3.5 h-3.5" />
              No phone yet. Both devices need the same Wi-Fi.
            </p>
          )}

          {last && (
            <div className="flex items-center gap-2 rounded-xl bg-emerald-500/[0.07] ring-1 ring-emerald-500/20 px-3 py-2">
              <Send className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
              <p className="text-[11px] text-emerald-100/90 min-w-0 flex-1 truncate" title={last.name}>
                <b className="font-semibold">{last.from}</b> sent <span className="font-mono">{last.name}</span> · {ago(last.at)}
              </p>
              {onOpenInEditor && last.path && (
                <button
                  onClick={() => onOpenInEditor(last.path)}
                  className="shrink-0 px-2 py-1 rounded bg-emerald-500/20 hover:bg-emerald-500/30 text-[10px] font-semibold text-emerald-100"
                >
                  Open
                </button>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2 pt-0.5">
            <button
              onClick={() => void makeCode()}
              disabled={busy}
              className="h-8 px-2.5 rounded-md bg-ink-800 hover:bg-ink-750 text-ink-200 text-[11px] font-semibold flex items-center gap-1.5 disabled:opacity-60"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
              New code
            </button>
            <button
              onClick={() => void copy()}
              disabled={!code}
              className="h-8 px-2.5 rounded-md bg-ink-800 hover:bg-ink-750 text-ink-200 text-[11px] font-semibold flex items-center gap-1.5 disabled:opacity-60"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              Copy link
            </button>
            {phones.length > 0 && (
              <button
                onClick={() => void forget()}
                className="h-8 px-2.5 rounded-md text-ink-400 hover:text-rose-300 hover:bg-rose-500/10 text-[11px] font-semibold flex items-center gap-1.5"
              >
                <Unplug className="w-3.5 h-3.5" />
                Sign out every phone
              </button>
            )}
          </div>
        </div>

        {/* The code, for whichever phone is in their hand */}
        <div className="lg:w-[300px] shrink-0 border-t lg:border-t-0 lg:border-l border-ink-800 bg-ink-950/40 p-4 flex flex-col items-center gap-3">
          <div className="grid grid-cols-2 gap-1 w-full p-1 rounded-lg bg-ink-900 ring-1 ring-ink-800">
            {([['app', 'Android app'], ['browser', 'Browser']] as const).map(([id, label]) => (
              <button
                key={id}
                onClick={() => setTarget(id)}
                aria-pressed={showing === id}
                className={`h-7 rounded-md text-[11px] font-semibold transition ${
                  showing === id ? 'bg-ink-750 text-ink-50 shadow-[inset_0_-2px_0_var(--color-signal-600)]' : 'text-ink-400 hover:text-ink-100'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {showing === 'app' ? (
            app?.available && app.payload ? (
              <>
                <Qr text={app.payload} size={188} className="shadow-[0_10px_40px_rgba(0,0,0,0.45)]" />
                <div className="text-center space-y-1">
                  <p className="text-[10px] text-ink-300 font-mono truncate max-w-[230px]" title={app.origin}>
                    {app.origin?.replace(/^https?:\/\//, '')}
                  </p>
                  <p className="text-[10px] text-ink-500 leading-snug">
                    Open Makia Auto Video Mobile and tap <b className="text-ink-300">Scan QR code</b>. It fills the secure
                    server, pairing token, and certificate trust automatically.
                    {app.full_ui ? ' The full editor is enabled on this computer too.' : ' The native AI editor is ready on this computer.'}
                  </p>
                  {app.pin && (
                    <p className="text-[9px] text-ink-600 font-mono truncate" title={app.pin}>
                      certificate pin {app.pin.slice(0, 12)}…
                    </p>
                  )}
                </div>
                <p className="text-[9px] text-ink-600 text-center flex items-center gap-1">
                  <ShieldCheck className="w-3 h-3 text-emerald-400/70" />
                  Secure HTTPS pairing; the token and certificate pin are only in this QR.
                </p>
              </>
            ) : (
              <div className="text-center space-y-2 py-3 px-1">
                <Smartphone className="w-5 h-5 mx-auto text-ink-600" />
                <p className="text-[10px] text-amber-300/90 leading-snug">{app?.reason ?? 'Reading the mobile settings…'}</p>
                <p className="text-[10px] text-ink-500 leading-snug">
                  Until then use <b className="text-ink-300">Browser</b>: the studio opens on the phone with nothing to set up.
                </p>
              </div>
            )
          ) : code ? (
            <>
              <Qr text={code.url} size={188} className="shadow-[0_10px_40px_rgba(0,0,0,0.45)]" />
              <div className="text-center space-y-1">
                <p className="text-[10px] text-ink-500 font-mono truncate max-w-[220px]" title={code.url}>
                  {code.url.replace(/^https?:\/\//, '')}
                </p>
                <p className="text-[10px] flex items-center justify-center gap-1.5 text-ink-400">
                  <ShieldCheck className="w-3 h-3 text-emerald-400/80" />
                  {left > 0 ? `Good for ${clock(left)} · only this screen` : 'Making a new code…'}
                </p>
              </div>
              {others.length > 0 && (
                <div className="text-center space-y-1">
                  <p className="text-[9px] text-ink-600">On another network?</p>
                  <div className="flex flex-wrap justify-center gap-1">
                    {others.map((base) => (
                      <button
                        key={base}
                        onClick={() =>
                          void copyPlain(`${base}/pair/${code.token}`).then((ok) =>
                            ok ? toast.success('Link copied') : toast.error('Copy blocked'),
                          )
                        }
                        className="px-1.5 py-0.5 rounded bg-ink-800/70 hover:bg-ink-750 text-[9px] font-mono text-ink-400 hover:text-ink-100"
                        title={`Copy the code's link for ${base}`}
                      >
                        {base.replace(/^https?:\/\//, '')}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {code.reachable ? (
                <p className="text-[10px] text-ink-600 text-center leading-snug">
                  Open to your home network while this code is on screen.
                </p>
              ) : (
                <p className="text-[10px] text-amber-300/90 text-center leading-snug">
                  This computer has no home-network address to open, so a phone cannot reach it yet. Join the Wi-Fi the phone
                  is on, then press New code.
                </p>
              )}
            </>
          ) : (
            <div className="w-[188px] h-[188px] rounded-xl bg-ink-900 animate-pulse grid place-items-center">
              <Sparkles className="w-6 h-6 text-ink-700" />
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
