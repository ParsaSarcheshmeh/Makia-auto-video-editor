import React, { useCallback, useEffect, useState } from 'react'
import { Check, Image as ImageIcon, Loader2, Mail, Palette, Send, Sparkles, Upload } from 'lucide-react'
import { Badge, Card, Field, inputCls } from '../AI/aiUi'
import { toast } from '../../lib/toast'
import {
  makeCover, planCover, siteCode, siteSignOut, siteState, siteVerify, uploadCover,
  type Cover, type CoverPlan, type SiteState,
} from '../../lib/agent'

/**
 * Covers: words in, a 1600x1000 brand picture out, and one button to publish it to the website's media library.
 *
 * Drawing happens on the studio's own machine (ffmpeg + the project fonts), so a cover can be made with no model and
 * no internet. Publishing is the website's own two-step sign-in: an email code, then the upload; the session is kept
 * on the server, never in this page.
 */

export const CoverPanel: React.FC = () => {
  const [headline, setHeadline] = useState('')
  const [kicker, setKicker] = useState('')
  const [accent, setAccent] = useState<'anar' | 'ink'>('anar')
  const [brief, setBrief] = useState('')
  const [plans, setPlans] = useState<CoverPlan[]>([])
  const [cover, setCover] = useState<Cover | null>(null)
  const [drawing, setDrawing] = useState(false)
  const [thinking, setThinking] = useState(false)
  const [site, setSite] = useState<SiteState | null>(null)
  const [siteError, setSiteError] = useState<string>('')
  const [email, setEmail] = useState('')
  const [code, setCode] = useState('')
  const [step, setStep] = useState<'idle' | 'code' | 'in'>('idle')
  const [busy, setBusy] = useState(false)
  const [media, setMedia] = useState<string | null>(null)

  const loadSite = useCallback(async () => {
    try {
      const state = await siteState()
      setSite(state)
      setStep(state.signed_in ? 'in' : 'idle')
    } catch (err) {
      setSite(null)
      setStep('idle')
      setSiteError(err instanceof Error ? err.message : 'The studio could not be asked about the website.')
    }
  }, [])

  useEffect(() => { void loadSite() }, [loadSite])

  const think = async () => {
    const words = brief.trim()
    if (!words) return toast.info('Describe the video in a few words first.')
    setThinking(true)
    try {
      const out = await planCover(words)
      setPlans(out.plans)
      if (out.plans.length === 0) toast.info('No model answered, so write the words yourself: the cover still draws.')
    } catch (err) {
      toast.error(`Could not ask for words: ${err instanceof Error ? err.message : err}`)
    } finally {
      setThinking(false)
    }
  }

  const draw = async () => {
    if (!headline.trim()) return toast.info('Write the headline first.')
    setDrawing(true)
    setMedia(null)
    try {
      setCover(await makeCover({ headline, kicker, accent }))
    } catch (err) {
      toast.error(`Could not draw the cover: ${err instanceof Error ? err.message : err}`)
    } finally {
      setDrawing(false)
    }
  }

  const askCode = async () => {
    setBusy(true)
    setSiteError('')
    try {
      await siteCode(email)
      setStep('code')
      toast.success('The site is sending a code to that address.')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const confirmCode = async () => {
    setBusy(true)
    try {
      const out = await siteVerify(email, code)
      setStep(out.signed_in ? 'in' : 'idle')
      await loadSite()
      if (out.signed_in) toast.success('Signed in to the website.')
      else toast.error('The website did not accept that code.')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const publish = async () => {
    if (!cover) return
    setBusy(true)
    try {
      const sent = await uploadCover(cover.id, `${headline.replace(/\s+/g, '-').slice(0, 40) || 'cover'}.png`)
      setMedia(sent.media.id)
      toast.success(`Published to the site as ${sent.media.id}`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err))
      await loadSite()                      // a refused session is forgotten server-side; the page should say so
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card
      title={<><ImageIcon className="w-4 h-4 text-signal-400" /> Cover</>}
      right={<Badge tone={site?.signed_in ? 'emerald' : 'ink'}>{site?.signed_in ? 'signed in' : 'not signed in'}</Badge>}
      className="min-w-0"
    >
      <div className="space-y-2.5">
        <Field label="Headline" hint="The hook. Sixteen characters a line, two lines at most.">
          <input value={headline} onChange={(e) => setHeadline(e.target.value)} className={inputCls} placeholder="چرا لپ‌تاپ وسط رندر هنگ می‌کنه" />
        </Field>
        <Field label="Kicker" hint="A topic label above the headline.">
          <input value={kicker} onChange={(e) => setKicker(e.target.value)} className={inputCls} placeholder="تست سخت‌افزار · رندر" />
        </Field>

        <div className="flex flex-wrap items-end gap-2">
          <div className="min-w-0">
            <div className="text-[11px] text-ink-400 mb-1 inline-flex items-center gap-1"><Palette className="w-3 h-3" /> Tone</div>
            <div className="flex gap-1" role="radiogroup" aria-label="Tone">
              {(['anar', 'ink'] as const).map((id) => (
                <button key={id} type="button" role="radio" aria-checked={accent === id} onClick={() => setAccent(id)}
                  className={`px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${accent === id ? 'bg-signal-500/20 border-signal-400 text-white' : 'border-ink-700 text-ink-400 hover:text-white hover:border-ink-500'}`}>
                  {id === 'anar' ? 'warm' : 'cool'}
                </button>
              ))}
            </div>
          </div>
          <button type="button" onClick={() => void draw()} disabled={drawing}
            className="inline-flex items-center gap-1.5 rounded-lg bg-signal-500 hover:bg-signal-400 px-2.5 py-1.5 text-[11px] font-semibold text-white disabled:opacity-40">
            {drawing ? <Loader2 className="w-3 h-3 animate-spin" /> : <ImageIcon className="w-3 h-3" />} Draw
          </button>
        </div>

        <details className="rounded-lg border border-ink-800 bg-ink-900/50 px-2.5 py-2">
          <summary className="cursor-pointer text-[11px] text-ink-300 inline-flex items-center gap-1.5"><Sparkles className="w-3 h-3 text-signal-400" /> Let the model write the words</summary>
          <div className="mt-2 space-y-2">
            <input value={brief} onChange={(e) => setBrief(e.target.value)} className={inputCls} placeholder="why laptops slow down under a long render" />
            <button type="button" onClick={() => void think()} disabled={thinking}
              className="inline-flex items-center gap-1.5 rounded-md border border-ink-700 px-2 py-1 text-[11px] text-ink-200 hover:border-ink-500 disabled:opacity-40">
              {thinking ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />} Suggest headlines
            </button>
            {plans.length > 0 && (
              <ul className="space-y-1">
                {plans.map((p, i) => (
                  <li key={i}>
                    <button type="button" onClick={() => { setHeadline(p.headline); setKicker(p.kicker); setAccent(p.accent) }}
                      className="w-full text-left rounded-md border border-ink-800 hover:border-signal-500/60 px-2 py-1.5">
                      <span className="block text-[11px] text-ink-100">{p.headline}</span>
                      <span className="block text-[10px] text-ink-500">{p.kicker}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </details>

        {cover && (
          <div className="space-y-2">
            <img src={cover.url} alt={cover.headline} className="w-full rounded-lg border border-ink-800" />
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="ink">{cover.width}×{cover.height}</Badge>
              <a href={cover.url} download className="text-[10px] text-ink-400 hover:text-white">download</a>
              {step === 'in' ? (
                <button type="button" onClick={() => void publish()} disabled={busy}
                  className="ml-auto inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 px-2.5 py-1.5 text-[11px] font-semibold text-emerald-200 disabled:opacity-40">
                  {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Upload className="w-3 h-3" />} Publish to the site
                </button>
              ) : (
                <span className="ml-auto text-[10px] text-ink-500">sign in below to publish</span>
              )}
            </div>
            {media && (
              <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-2 py-1.5 text-[11px] text-emerald-200 inline-flex items-center gap-1.5">
                <Check className="w-3 h-3" /> Published: media {media}
              </div>
            )}
          </div>
        )}

        <div className="rounded-lg border border-ink-800 bg-ink-900/40 px-2.5 py-2">
          <div className="text-[11px] text-ink-300 inline-flex items-center gap-1.5"><Mail className="w-3 h-3" /> {site?.site?.replace(/^https?:\/\//, '') || 'the website'}</div>
          {siteError && <div className="mt-1 text-[10px] text-rose-300 break-words" role="alert">{siteError}</div>}
          {step === 'in' ? (
            <div className="mt-1.5 flex items-center gap-2">
              <span className="text-[10px] text-ink-500">Ready to publish covers.</span>
              <button type="button" onClick={() => void siteSignOut().then(() => { setStep('idle'); void loadSite() })
                  .catch((err) => toast.error(err instanceof Error ? err.message : String(err)))}
                className="ml-auto text-[10px] text-ink-500 hover:text-ink-200">sign out</button>
            </div>
          ) : step === 'idle' ? (
            <div className="mt-1.5 flex gap-1.5">
              <input value={email} onChange={(e) => setEmail(e.target.value)} className={inputCls} placeholder="you@example.com" type="email" />
              <button type="button" onClick={() => void askCode()} disabled={busy || !email.includes('@')}
                className="shrink-0 inline-flex items-center gap-1 rounded-md border border-ink-700 px-2 py-1 text-[11px] text-ink-200 hover:border-ink-500 disabled:opacity-40">
                {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Send className="w-3 h-3" />} Email a code
              </button>
            </div>
          ) : (
            <div className="mt-1.5 flex gap-1.5">
              <input value={code} onChange={(e) => setCode(e.target.value)} className={inputCls} placeholder="the 6-digit code" inputMode="numeric" />
              <button type="button" onClick={() => void confirmCode()} disabled={busy || code.trim().length < 4}
                className="shrink-0 inline-flex items-center gap-1 rounded-md bg-signal-500/20 hover:bg-signal-500/30 px-2 py-1 text-[11px] font-semibold text-signal-200 disabled:opacity-40">
                {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Check className="w-3 h-3" />} Sign in
              </button>
            </div>
          )}
        </div>
      </div>
    </Card>
  )
}
