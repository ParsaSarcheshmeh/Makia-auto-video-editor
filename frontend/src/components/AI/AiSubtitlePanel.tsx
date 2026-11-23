import React, { useState } from 'react'
import { Brain, Check, ChevronDown, ChevronRight, Highlighter, Languages, ShieldCheck, Undo2 } from 'lucide-react'
import type { Caption } from '../../types'
import { LANGUAGES, useAiJob } from '../../lib/ai'
import { SpokenLanguageSelect } from '../../lib/spokenLanguage'
import { useTaskLabel } from '../../lib/aiContext'
import { toast } from '../../lib/toast'
import { Badge, JobStatus, selectCls } from './aiUi'
import { Select } from '../Select'

interface Props {
  captions: Caption[]
  onUpdateCaptions: (next: Caption[]) => void
  language: string
  videoPath: string | null
  onSelectCaption: (id: string) => void
  onSeek: (t: number) => void
  onOpenModels: () => void
}

interface Flag { id: string; index: number; issues: string[]; score: number }
interface Suggestion { id: string; before: string; after: string; reason: string }
interface VerifyResult { flags: Flag[]; suggestions: Suggestion[]; model: string | null; ai: boolean; error: string | null; warning: string }
interface EmphasisResult { captions: Caption[]; report: { engine: string; model: string | null; marked: number; prosody: boolean; error: string | null; warning: string } }
interface TranslateResult { captions: Caption[]; report: { units: number; untranslated: number; model: string | null; warning: string } }

const ISSUE: Record<string, string> = {
  uncertain_words: 'unsure words', repeated_word: 'repeated word', repeats_previous: 'same as previous line', too_fast: 'too fast to read',
  likely_hallucination: 'probably not speech', arabic_letters: 'Arabic letters', unexpected_latin: 'Latin letters',
}

const Tool: React.FC<{ icon: React.ReactNode; title: string; hint: string; open: boolean; onToggle: () => void; children: React.ReactNode }> = ({ icon, title, hint, open, onToggle, children }) => (
  <div className="tile rounded-xl">
    <button onClick={onToggle} className="w-full flex items-center gap-2 px-2.5 py-2 text-left" aria-expanded={open}>
      <span className="text-signal-400">{icon}</span>
      <span className="flex-1 min-w-0"><span className="block text-xs font-semibold text-ink-100">{title}</span><span className="block text-[10px] text-ink-500 truncate">{hint}</span></span>
      {open ? <ChevronDown className="w-3.5 h-3.5 text-ink-500" /> : <ChevronRight className="w-3.5 h-3.5 text-ink-500" />}
    </button>
    {open && <div className="px-2.5 pb-2.5">{children}</div>}
  </div>
)

/** Compact AI tools for the caption list: check & fix, highlight words, translate. */
export const AiSubtitlePanel: React.FC<Props> = ({ captions, onUpdateCaptions, language, videoPath, onSelectCaption, onSeek, onOpenModels }) => {
  const [open, setOpen] = useState<'verify' | 'emph' | 'tr' | null>(null)
  const speech = useTaskLabel('transcribe')
  const disabled = captions.length === 0

  // verify
  const verifyJob = useAiJob<VerifyResult>()
  const [scope, setScope] = useState<'flagged' | 'all'>('flagged')
  const [verify, setVerify] = useState<VerifyResult | null>(null)
  const [picked, setPicked] = useState<Set<string>>(new Set())

  const runVerify = async () => {
    setVerify(null)
    const res = await verifyJob.run('/api/ai/subtitles/verify', { captions, language, scope })
    if (res) {
      setVerify(res)
      setPicked(new Set(res.suggestions.map((s) => s.id)))
    }
  }
  const applyFixes = async () => {
    const fixes = (verify?.suggestions || []).filter((s) => picked.has(s.id)).map((s) => ({ id: s.id, after: s.after }))
    if (!fixes.length) return
    const res = await fetch('/api/ai/subtitles/apply-fixes', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ captions, fixes }) })
    if (!res.ok) return toast.error('Could not apply the fixes')
    const next: Caption[] = (await res.json()).captions
    // Count what really changed: a fix whose subtitle was edited or removed since the check does nothing, and saying "applied" then would be a lie.
    const before = new Map(captions.map((c) => [c.id, c.text]))
    const changed = next.filter((c) => fixes.some((f) => f.id === c.id) && before.get(c.id) !== c.text).length
    if (changed === 0) {
      toast.info('Nothing was changed: those subtitles were edited or removed since the check. Run the check again.')
      setVerify(null)
      return
    }
    onUpdateCaptions(next)
    toast.success(changed === fixes.length ? `Applied ${changed} fix${changed === 1 ? '' : 'es'}` : `Applied ${changed} of ${fixes.length} fixes; the rest had been edited since the check`)
    setVerify(null)
  }

  // emphasize
  const emphJob = useAiJob<EmphasisResult>()
  const [mode, setMode] = useState<'auto' | 'ai' | 'rules'>('auto')
  const [density, setDensity] = useState(0.35)
  const [colorize, setColorize] = useState(false)
  const [replace, setReplace] = useState(true)
  const [emphReport, setEmphReport] = useState<EmphasisResult['report'] | null>(null)
  const runEmphasize = async () => {
    setEmphReport(null)
    const res = await emphJob.run('/api/ai/subtitles/emphasize', { captions, language, mode, density, colorize, replace, video_path: videoPath })
    if (res) {
      onUpdateCaptions(res.captions)
      setEmphReport(res.report)
      toast.success(`Highlighted ${res.report.marked} words`)
    }
  }

  // translate
  const trJob = useAiJob<TranslateResult>()
  const [target, setTarget] = useState('en')
  const [trReport, setTrReport] = useState<TranslateResult['report'] | null>(null)
  const translated = captions.some((c) => c.original)
  const runTranslate = async () => {
    setTrReport(null)
    const res = await trJob.run('/api/ai/subtitles/translate', { captions, source: language, target })
    if (res) {
      onUpdateCaptions(res.captions)
      setTrReport(res.report)
      toast.success(`Translated to ${LANGUAGES.find((l) => l.code === target)?.name || target}`)
    }
  }
  const restore = () => {
    onUpdateCaptions(captions.map((c) => (c.original ? { id: c.id, start: c.start, end: c.end, text: c.original.text, words: c.original.words } : c)))
    setTrReport(null)
    toast.info('Original text restored')
  }

  const flagCount = verify?.flags.length || 0
  return (
    <div className="p-2.5 border-b border-ink-800 space-y-2" aria-label="AI subtitle tools">
      <div className="flex items-center gap-2">
        <Brain className="w-3.5 h-3.5 text-fuchsia-400" />
        <span className="eyebrow !text-ink-300 flex-1">AI subtitles</span>
        <SpokenLanguageSelect className={`${selectCls} !w-auto !py-0.5 !text-[10px] max-w-[11rem]`} />
      </div>
      <button onClick={onOpenModels} className="text-[10px] text-ink-500 hover:text-ink-300 text-left w-full truncate" title="Change in AI Models">
        Speech: {speech.label ? <span className="text-ink-300">{speech.label}</span> : <span className="text-amber-300">not set up</span>} · change
      </button>

      <Tool icon={<ShieldCheck className="w-4 h-4" />} title="Check & fix text" hint="Finds mistakes, you choose what to apply" open={open === 'verify'} onToggle={() => setOpen(open === 'verify' ? null : 'verify')}>
        <div className="flex items-center gap-2">
          <Select<'flagged' | 'all'> className={`${selectCls} !text-[11px]`} value={scope} onChange={setScope} ariaLabel="Which lines to check"
            options={[{ value: 'flagged', label: 'Only lines that look wrong' }, { value: 'all', label: 'Every line (slower)' }]} />
          <button onClick={() => void runVerify()} disabled={disabled || verifyJob.running} className="shrink-0 px-3 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:opacity-50">Check</button>
        </div>
        <JobStatus job={verifyJob} onDismiss={verifyJob.clearError} />
        {verify && (
          <div className="mt-2 space-y-2">
            <div className="text-[10px] text-ink-400 flex flex-wrap gap-1 items-center">
              <Badge tone={flagCount ? 'amber' : 'emerald'}>{flagCount} suspicious line{flagCount === 1 ? '' : 's'}</Badge>
              {verify.ai ? <Badge tone="signal">{verify.suggestions.length} fix{verify.suggestions.length === 1 ? '' : 'es'} by {verify.model}</Badge> : <Badge tone="ink">no AI model used</Badge>}
            </div>
            {verify.warning && <p className="text-[10px] text-amber-300">{verify.warning}</p>}
            {verify.error && <p className="text-[10px] text-amber-300 break-words">{verify.error}</p>}
            {verify.suggestions.map((s) => (
              <label key={s.id} className="flex gap-2 rounded-lg bg-ink-950 border border-ink-800 p-2 text-[11px] cursor-pointer">
                <input type="checkbox" className="mt-0.5 accent-signal-500" checked={picked.has(s.id)} onChange={(e) => { const n = new Set(picked); if (e.target.checked) n.add(s.id); else n.delete(s.id); setPicked(n) }} />
                <span className="min-w-0 flex-1" dir="auto">
                  <span className="block text-rose-300/80 line-through break-words">{s.before}</span>
                  <span className="block text-emerald-300 break-words">{s.after}</span>
                  {s.reason && <span className="block text-[10px] text-ink-500 mt-0.5">{s.reason}</span>}
                </span>
              </label>
            ))}
            {verify.suggestions.length > 0 && (
              <button onClick={() => void applyFixes()} disabled={picked.size === 0} className="w-full py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold disabled:opacity-50 flex items-center justify-center gap-1"><Check className="w-3.5 h-3.5" /> Apply {picked.size} selected</button>
            )}
            {verify.flags.length > 0 && (
              <details className="text-[10px] text-ink-400">
                <summary className="cursor-pointer">Why lines were flagged</summary>
                <ul className="mt-1 space-y-1">
                  {verify.flags.slice(0, 40).map((f) => {
                    const cap = captions.find((c) => c.id === f.id)
                    return (
                      <li key={f.id}>
                        <button className="text-left hover:text-white" onClick={() => { onSelectCaption(f.id); if (cap) onSeek(cap.start) }}>
                          <span className="font-mono text-ink-500">#{f.index + 1}</span> {f.issues.map((i) => ISSUE[i] || i).join(', ')}
                        </button>
                      </li>
                    )
                  })}
                </ul>
              </details>
            )}
          </div>
        )}
      </Tool>

      <Tool icon={<Highlighter className="w-4 h-4" />} title="Highlight words" hint="Picks the words worth stressing" open={open === 'emph'} onToggle={() => setOpen(open === 'emph' ? null : 'emph')}>
        <div className="grid grid-cols-3 gap-1">
          {([['auto', 'Auto'], ['ai', 'AI picks'], ['rules', 'Smart rules']] as const).map(([k, label]) => (
            <button key={k} onClick={() => setMode(k)} className={`py-1 rounded-md text-[10px] font-semibold ${mode === k ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>{label}</button>
          ))}
        </div>
        <label className="block text-[11px] text-ink-400 mt-2">
          <span className="flex justify-between"><span>How many captions get a highlight</span><span className="font-mono text-ink-300">{Math.round(density * 100)}%</span></span>
          <input type="range" min={0.1} max={0.8} step={0.05} value={density} onChange={(e) => setDensity(parseFloat(e.target.value))} className="w-full accent-signal-500" />
        </label>
        <label className="flex items-center gap-2 text-[11px] text-ink-300 mt-1.5"><input type="checkbox" className="accent-signal-500" checked={colorize} onChange={(e) => setColorize(e.target.checked)} /> Colour by meaning (numbers yellow, emotion red, names blue)</label>
        <label className="flex items-center gap-2 text-[11px] text-ink-300 mt-1"><input type="checkbox" className="accent-signal-500" checked={replace} onChange={(e) => setReplace(e.target.checked)} /> Replace earlier highlights</label>
        <button onClick={() => void runEmphasize()} disabled={disabled || emphJob.running} className="mt-2 w-full py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:opacity-50">Highlight words</button>
        <JobStatus job={emphJob} onDismiss={emphJob.clearError} />
        {emphReport && (
          <p className="text-[10px] text-ink-400 mt-2 leading-relaxed">
            Marked <b className="text-ink-200">{emphReport.marked}</b> words using {emphReport.engine === 'ai' ? <b className="text-ink-200">{emphReport.model}</b> : 'smart rules'}
            {emphReport.prosody ? ', plus how loud and long each word was spoken' : ''}.
            {emphReport.error && <span className="block text-amber-300">AI step skipped: {emphReport.error}</span>}
            {emphReport.warning && <span className="block text-amber-300">{emphReport.warning}</span>}
            <span className="block text-ink-500">Undo (Ctrl+Z) brings the old look back.</span>
          </p>
        )}
      </Tool>

      <Tool icon={<Languages className="w-4 h-4" />} title="Translate captions" hint="Keeps every caption's timing" open={open === 'tr'} onToggle={() => setOpen(open === 'tr' ? null : 'tr')}>
        <div className="flex items-center gap-2">
          <Select className={`${selectCls} !text-[11px]`} value={target} onChange={setTarget} ariaLabel="Translate into"
            options={LANGUAGES.filter((l) => l.code !== language).map((l) => ({ value: l.code, label: l.name }))} />
          <button onClick={() => void runTranslate()} disabled={disabled || trJob.running} className="shrink-0 px-3 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:opacity-50">Translate</button>
        </div>
        <JobStatus job={trJob} onDismiss={trJob.clearError} />
        {trReport && (
          <p className="text-[10px] text-ink-400 mt-2">
            {trReport.units} sentences translated by <b className="text-ink-200">{trReport.model}</b>.
            {trReport.untranslated > 0 && <span className="block text-amber-300">{trReport.untranslated} could not be translated and stay in the original language.</span>}
            {trReport.warning && <span className="block text-amber-300">{trReport.warning}</span>}
          </p>
        )}
        {translated && (
          <button onClick={restore} className="mt-2 w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-100 text-[11px] flex items-center justify-center gap-1"><Undo2 className="w-3.5 h-3.5" /> Restore the original text</button>
        )}
      </Tool>
    </div>
  )
}
