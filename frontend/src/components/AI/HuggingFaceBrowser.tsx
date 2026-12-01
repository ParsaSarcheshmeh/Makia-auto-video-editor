import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowUpCircle, Brain, Check, ChevronLeft, Download, Eye, FileBox,
  Globe, HardDrive, Image as ImageIcon, Languages, Layers, Loader2, Mic, Music, Search, Sparkles,
  Star, Trash2, Zap,
} from 'lucide-react'
import type {
  AiDownload, HfBenchmark, HfChoice, HfModelInfo, HfModelRow, HfSection, HfUpgrade,
} from '../../lib/ai'
import { fmtBytes } from '../../lib/ai'
import { toast } from '../../lib/toast'
import { Badge, Bar, Card, inputCls } from './aiUi'

const SECTION_ICON: Record<string, typeof Brain> = {
  chat: Brain, translate: Languages, vision: Eye, image: ImageIcon, music: Music, speech: Mic, other: FileBox,
}

const count = (n: number) => (n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : String(n))

/** What a "fits" answer means to the person reading it. */
const FIT_NOTE: Record<string, { label: string; tone: string }> = {
  gpu: { label: 'Fits on the GPU', tone: 'text-emerald-300' },
  ram: { label: 'Runs from RAM, slower', tone: 'text-amber-300' },
  no: { label: 'Too big for this machine', tone: 'text-rose-300' },
}

/** Group the scores the model card published, so 24 numbers stay readable. */
function groupBenchmarks(rows: HfBenchmark[]): { group: string; rows: HfBenchmark[] }[] {
  const out: { group: string; rows: HfBenchmark[] }[] = []
  for (const b of rows) {
    const last = out[out.length - 1]
    if (last && last.group === b.group) last.rows.push(b)
    else out.push({ group: b.group, rows: [b] })
  }
  return out
}

interface Props {
  owner: boolean
  downloads: AiDownload[]
  onChanged: () => void
}

export const HuggingFaceBrowser: React.FC<Props> = ({ owner, downloads, onChanged }) => {
  const [sections, setSections] = useState<HfSection[]>([])
  const [query, setQuery] = useState('')
  const [section, setSection] = useState('')
  const [ggufOnly, setGgufOnly] = useState(false)
  const [rows, setRows] = useState<HfModelRow[]>([])
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState('')
  const [detail, setDetail] = useState<HfModelInfo | null>(null)
  const [loadingDetail, setLoadingDetail] = useState('')
  const [picked, setPicked] = useState('')
  const [installing, setInstalling] = useState(false)
  const [upgrades, setUpgrades] = useState<HfUpgrade[]>([])
  const [showUpgrades, setShowUpgrades] = useState(false)
  const seq = useRef(0)

  useEffect(() => {
    fetch('/api/ai/hf/sections').then((r) => r.json()).then((d) => setSections(d.sections || [])).catch(() => {})
  }, [])

  const runSearch = useCallback(async (q: string, sec: string, gguf: boolean) => {
    const mine = ++seq.current
    setSearching(true)
    setSearchError('')
    try {
      const res = await fetch('/api/ai/hf/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, section: sec, gguf_only: gguf, limit: 24 }),
      })
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Search failed')
      const data = await res.json()
      if (mine === seq.current) setRows(data.models || [])
    } catch (e) {
      if (mine === seq.current) { setRows([]); setSearchError(e instanceof Error ? e.message : 'Search failed') }
    } finally {
      if (mine === seq.current) setSearching(false)
    }
  }, [])

  // Debounced so typing does not fire a request per keystroke.
  useEffect(() => {
    const t = setTimeout(() => void runSearch(query, section, ggufOnly), query ? 450 : 0)
    return () => clearTimeout(t)
  }, [query, section, ggufOnly, runSearch])

  const loadUpgrades = async () => {
    const next = !showUpgrades
    setShowUpgrades(next)
    if (!next) return
    setUpgrades([])
    try {
      const r = await fetch('/api/ai/hf/upgrades').then((x) => x.json())
      setUpgrades(r.upgrades || [])
    } catch { setUpgrades([]) }
  }

  const openModel = async (repo: string) => {
    setLoadingDetail(repo)
    setDetail(null)
    setPicked('')
    try {
      const res = await fetch(`/api/ai/hf/model?repo=${encodeURIComponent(repo)}`)
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not read that model')
      const info: HfModelInfo = await res.json()
      setDetail(info)
      // The server already worked out which level suits this machine and which
      // fit; selecting it here means Download always works first press.
      setPicked((info.choices.find((c) => c.recommended) || info.choices[0])?.label || '')
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not read that model')
    } finally { setLoadingDetail('') }
  }

  const install = async () => {
    if (!detail || !picked) return
    setInstalling(true)
    try {
      const res = await fetch('/api/ai/hf/install', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo: detail.id, choice: picked }),
      })
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not start the download')
      toast.success(`Downloading ${detail.name} ${picked}`)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not start the download')
    } finally { setInstalling(false) }
  }

  const uninstall = async (repo: string, name: string) => {
    if (!window.confirm(`Delete ${name} from this computer?`)) return
    const res = await fetch(`/api/ai/hf/install?repo=${encodeURIComponent(repo)}`, { method: 'DELETE' })
    if (res.ok) toast.success(`Removed ${name}`)
    else toast.error('Could not remove that model')
    onChanged()
  }

  const downloadFor = (repo: string) => downloads.find((d) => d.id === `hf:${repo}`)
  const benchGroups = useMemo(() => groupBenchmarks(detail?.benchmarks || []), [detail])

  // ── detail view ──
  if (loadingDetail || detail) {
    const dl = detail ? downloadFor(detail.id) : undefined
    const running = dl && ['running', 'queued', 'installing'].includes(dl.state)
    const chosen = detail?.choices.find((c) => c.label === picked)
    const ab = detail?.abilities
    return (
      <Card title={<><Search className="w-4 h-4 text-signal-400" /> Model details</>} right={
        <button onClick={() => { setDetail(null); setPicked('') }} className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200">
          <ChevronLeft className="w-3 h-3" /> Back to search
        </button>
      }>
        {!detail && <div className="flex items-center gap-2 text-[11px] text-ink-400"><Loader2 className="w-3.5 h-3.5 animate-spin" /> Reading {loadingDetail} from Hugging Face…</div>}
        {detail && (
          <div className="space-y-4">
            <div>
              <h4 className="text-sm font-bold text-white break-all">{detail.id}</h4>
              <div className="flex flex-wrap items-center gap-1 mt-1.5">
                <Badge tone="signal">{sections.find((s) => s.id === detail.section)?.label || detail.section}</Badge>
                {detail.license && <Badge tone="ink">{detail.license}</Badge>}
                {detail.generation && <Badge tone="violet">generation {detail.generation}</Badge>}
                {detail.size && <Badge tone="ink">{detail.size}</Badge>}
                <Badge tone="ink"><Download className="w-2.5 h-2.5 mr-1" />{count(detail.downloads)}</Badge>
                <Badge tone="ink"><Star className="w-2.5 h-2.5 mr-1" />{count(detail.likes)}</Badge>
                <Badge tone="ink">updated {detail.updated}</Badge>
                {detail.gated && <Badge tone="amber" title="This repository requires accepting a licence on Hugging Face before it can be downloaded">Gated</Badge>}
              </div>
              <p className="text-[11px] text-ink-400 mt-2 leading-snug">{detail.summary || detail.reason}</p>
              {detail.needs && <p className="text-[11px] text-amber-300 mt-1.5 flex gap-1.5"><AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-px" />{detail.needs}</p>}
            </div>

            {detail.version_status?.known && (
              <div className={`rounded-lg border p-2.5 text-[11px] ${detail.version_status.is_latest ? 'border-emerald-500/30 bg-emerald-500/5 text-emerald-200' : 'border-amber-500/30 bg-amber-500/5 text-amber-200'}`}>
                {detail.version_status.is_latest
                  ? <>This is the current generation of the {detail.version_status.family} family.</>
                  : <>The {detail.version_status.family} family has moved on to <b>{detail.version_status.latest}</b>; this is {detail.version_status.generation}. {detail.version_status.note}</>}
              </div>
            )}

            {/* Abilities: what this model can do, read from its own config. */}
            {!!ab?.list.length && (
              <div>
                <h5 className="eyebrow mb-1.5">What it can do</h5>
                <div className="flex flex-wrap gap-1">
                  {ab.vision && <Badge tone="signal"><Eye className="w-2.5 h-2.5 mr-1" />{ab.video ? 'Images and video' : 'Images'}</Badge>}
                  {ab.audio && <Badge tone="signal"><Mic className="w-2.5 h-2.5 mr-1" />Audio</Badge>}
                  {ab.moe && <Badge tone="violet"><Layers className="w-2.5 h-2.5 mr-1" />Mixture of experts</Badge>}
                  {ab.params_b > 0 && <Badge tone="ink">{ab.params_b}B parameters</Badge>}
                  {ab.active_b > 0 && <Badge tone="emerald" title="Only this much runs per word, which is why a large model can still be quick">{ab.active_b}B active</Badge>}
                  {ab.context >= 1000 && <Badge tone="ink">{Math.round(ab.context / 1000)}k context</Badge>}
                  {ab.arch && <Badge tone="ink" title={ab.based_on === 'base_model' ? `Read from ${ab.source}, the model this build was made from` : 'Read from this model’s own configuration'}>{ab.arch}</Badge>}
                </div>
                {ab.based_on === 'base_model' && (
                  <p className="text-[10px] text-ink-500 mt-1.5">Read from {ab.source}, the model this quantized build was made from.</p>
                )}
              </div>
            )}

            {detail.benchmarks.length > 0 && (
              <div>
                <h5 className="eyebrow mb-1.5">
                  Scores from its model card <span className="normal-case font-normal text-ink-500">({detail.benchmarks.length})</span>
                </h5>
                <div className="space-y-2.5">
                  {benchGroups.map((g) => (
                    <div key={g.group || 'other'}>
                      {g.group && <div className="text-[10px] font-semibold text-ink-500 mb-1">{g.group}</div>}
                      <div className="grid grid-cols-2 md:grid-cols-3 gap-1.5">
                        {g.rows.map((b) => (
                          <div key={b.name} className="rounded-lg bg-ink-950 border border-ink-800 px-2 py-1.5 min-w-0"
                            title={b.name}>
                            <div className="text-[10px] text-ink-400 truncate" title={b.name}>{b.name}</div>
                            <div className="flex items-baseline gap-1">
                              <span className="text-[13px] font-semibold text-white font-mono">{b.score}{b.unit}</span>
                              {b.compared > 0 && (
                                <span className={`text-[9px] ${b.beat === b.compared ? 'text-emerald-400' : 'text-ink-500'}`}
                                  title={`Best of the ${b.compared} models compared in this row of the card`}>
                                  {b.beat}/{b.compared} best
                                </span>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
                <p className="text-[10px] text-ink-500 mt-1.5">Read from the comparison tables in the model card, using the column for this exact model. These are its authors’ own numbers.</p>
              </div>
            )}

            {/* The quantization choice: one entry per level, not one per file. */}
            <div>
              <h5 className="eyebrow mb-1.5">Which build to download</h5>
              {detail.choices.length === 0 && (
                <p className="text-[11px] text-ink-500">This repository has no weight file the studio can load.</p>
              )}
              <div className="grid gap-1">
                {detail.choices.map((c: HfChoice) => {
                  const fit = FIT_NOTE[c.fit]
                  const disabled = !c.fits_disk || c.fit === 'no'
                  return (
                    <button key={c.label} disabled={disabled}
                      onClick={() => setPicked(c.label)}
                      className={`flex items-start gap-2 rounded-lg border px-2 py-1.5 text-left min-w-0 transition-colors ${
                        picked === c.label ? 'border-signal-500 bg-signal-500/10'
                          : disabled ? 'border-ink-800/60 bg-ink-950/40 opacity-45'
                            : 'border-ink-800 bg-ink-950 hover:border-ink-600'}`}>
                      <span className={`w-3 h-3 rounded-full border shrink-0 mt-0.5 ${picked === c.label ? 'bg-signal-500 border-signal-400' : 'border-ink-600'}`} />
                      <span className="flex-1 min-w-0">
                        <span className="flex flex-wrap items-center gap-1">
                          <span className="text-[11px] font-semibold text-ink-100">{c.label}</span>
                          {c.recommended && <Badge tone="emerald"><Sparkles className="w-2.5 h-2.5 mr-0.5" />best here</Badge>}
                          {c.dynamic && <Badge tone="violet" title="Unsloth Dynamic: the important tensors keep a higher precision than the bulk, so it beats a plain quant of the same size">dynamic</Badge>}
                          {c.bits > 0 && <Badge tone="ink">~{c.bits.toFixed(1)} bit</Badge>}
                          {c.shards > 1 && <Badge tone="ink" title="Split across several files; all of them download together">{c.shards} files</Badge>}
                          {c.broken && <Badge tone="rose">known broken</Badge>}
                        </span>
                        <span className="flex flex-wrap items-center gap-1.5 mt-0.5">
                          <span className="text-[10px] font-mono text-ink-300">{c.size_gb.toFixed(2)} GB</span>
                          <span className={`text-[10px] ${fit.tone}`}>{fit.label}</span>
                          {!c.fits_disk && <span className="text-[10px] text-rose-300 flex items-center gap-0.5"><HardDrive className="w-2.5 h-2.5" />not enough disk</span>}
                        </span>
                        {c.warning && <span className="block text-[10px] text-amber-300/90 mt-0.5">{c.warning}</span>}
                      </span>
                    </button>
                  )
                })}
              </div>

              {detail.required.length > 0 && (
                <p className="text-[10px] text-ink-500 mt-2">
                  <span className="text-ink-400">Comes with it:</span>{' '}
                  {detail.required.map((f) => f.name.split('/').pop()).join(', ')} — downloaded automatically.
                </p>
              )}
              {detail.drafts.length > 0 && (
                <p className="text-[10px] text-ink-600 mt-1">
                  Also in this repository: {detail.drafts.length} speculative-decoding draft{detail.drafts.length > 1 ? 's' : ''}
                  {' '}({detail.drafts.reduce((a, f) => a + f.size, 0) > 0 ? fmtBytes(detail.drafts.reduce((a, f) => a + f.size, 0)) : '?'}).
                  The studio does not use them, so they are not offered.
                </p>
              )}
            </div>

            {/* Sizes of the same family, so a bigger or smaller sibling is one click away. */}
            {!!detail.siblings?.sizes?.length && (
              <div>
                <h5 className="eyebrow mb-1.5">
                  Other sizes of {detail.family} {detail.generation}
                </h5>
                <div className="flex flex-wrap gap-1">
                  {detail.siblings.sizes.slice(0, 10).map((s) => (
                    <button key={s.id} onClick={() => void openModel(s.id)}
                      className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200">
                      {s.size || s.name}
                      {s.gguf && <Zap className="w-2.5 h-2.5 text-emerald-400" />}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {running && dl && (
              <div>
                <div className="flex justify-between text-[10px] text-ink-400 mb-1">
                  <span>{fmtBytes(dl.done_bytes)} of {fmtBytes(dl.total_bytes)}</span>
                  <span>{dl.speed ? `${fmtBytes(dl.speed)}/s` : 'starting…'} · {Math.round(dl.percent)}%</span>
                </div>
                <Bar percent={dl.percent} />
                {chosen && chosen.shards > 1 && (
                  <p className="text-[10px] text-ink-500 mt-1">{chosen.shards} files downloading together; all are needed.</p>
                )}
              </div>
            )}
            {dl?.state === 'error' && <p className="text-[11px] text-rose-300 break-words">Download stopped: {dl.error}. Press Download to continue.</p>}

            {owner && (
              <div className="flex gap-2">
                {!running && (
                  <button onClick={() => void install()} disabled={!picked || installing}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:opacity-40">
                    {installing ? <Loader2 className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
                    {dl && (dl.state === 'error' || dl.state === 'cancelled') ? 'Resume download' : `Download ${picked || ''}`}
                  </button>
                )}
                {running && (
                  <button onClick={async () => { await fetch(`/api/ai/models/hf:${detail.id}/cancel`, { method: 'POST' }); onChanged() }}
                    className="px-3 py-1.5 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200">Cancel</button>
                )}
                {dl?.state === 'done' && (
                  <button onClick={() => void uninstall(detail.id, detail.name)} className="flex items-center gap-1 px-2.5 py-1.5 rounded-md text-[11px] text-ink-400 hover:text-rose-300 hover:bg-rose-500/10">
                    <Trash2 className="w-3 h-3" /> Delete from this computer
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </Card>
    )
  }

  // ── search view ──
  return (
    <Card title={<><Globe className="w-4 h-4 text-ink-400" /> Browse Hugging Face</>} right={
      <button onClick={() => void loadUpgrades()} className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold ${showUpgrades ? 'bg-amber-500/20 text-amber-200' : 'bg-ink-800 text-ink-200 hover:bg-ink-700'}`}>
        <ArrowUpCircle className="w-3 h-3" /> Newer versions
      </button>
    }>
      <p className="text-[11px] text-ink-400 leading-relaxed mb-3">
        Search the whole of Hugging Face and download anything the studio can run. Every model is sorted into the section it
        belongs to, what it can actually do is read from its own configuration, its benchmark scores come from its model card, and you are
        told when a family has released something newer.
      </p>

      {showUpgrades && (
        <div className="mb-3 rounded-xl border border-amber-500/30 bg-amber-500/5 p-3">
          <h4 className="text-[11px] font-bold uppercase tracking-wider text-amber-200 mb-2">Your models that have been superseded</h4>
          {upgrades.length === 0 && (
            <p className="text-[11px] text-ink-400">
              {loadingDetail ? 'Checking the hub…' : 'Nothing to report: everything installed is the current generation of its family.'}
            </p>
          )}
          <div className="space-y-2">
            {upgrades.map((u) => {
              const s = u.suggestion
              return (
                <div key={u.id} className="flex items-start gap-2 flex-wrap">
                  <div className="flex-1 min-w-0">
                    <div className="text-[12px] text-white font-semibold break-words">{u.name}</div>
                    <div className="text-[10px] text-ink-400">
                      {u.family}: you have {u.have || 'an older build'}
                      {u.newer.length > 1 ? `, and ${u.newer.join(', ')} are newer` : ''}
                      {u.newer.length > 1 ? '. Current is ' : '; current is '}{u.latest}. {u.note}
                    </div>
                    {s?.size_match === 'any' && (
                      <div className="text-[10px] text-amber-300/90 mt-0.5">
                        No {u.have} build exists for {s.generation}; this one is a different size.
                      </div>
                    )}
                  </div>
                  {s?.repo ? (
                    <button onClick={() => void openModel(s.repo!)} className="px-2 py-1 rounded-md bg-amber-500/20 hover:bg-amber-500/30 text-amber-100 text-[10px] font-semibold shrink-0 flex items-center gap-1">
                      <Check className="w-3 h-3" /> See {s.repo.split('/').pop()}
                    </button>
                  ) : <span className="text-[10px] text-ink-500 shrink-0">No GGUF build found yet</span>}
                </div>
              )
            })}
          </div>
        </div>
      )}

      <div className="flex gap-2 mb-2">
        <div className="relative flex-1 min-w-0">
          <Search className="w-3.5 h-3.5 text-ink-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search models, e.g. Qwen3.8 GGUF, Hy-MT2, whisper"
            className={`${inputCls} pl-8`} aria-label="Search Hugging Face" />
        </div>
        <button onClick={() => setGgufOnly((v) => !v)} title="Only show models the studio can run locally"
          className={`px-2.5 py-1.5 rounded-lg text-[11px] font-semibold shrink-0 ${ggufOnly ? 'bg-emerald-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>
          GGUF only
        </button>
      </div>

      <div className="flex flex-wrap gap-1 mb-3">
        <button onClick={() => setSection('')} className={`px-2 py-1 rounded-md text-[10px] font-semibold ${section === '' ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>Everything</button>
        {sections.filter((s) => s.id !== 'other').map((s) => {
          const Icon = SECTION_ICON[s.id] || FileBox
          return (
            <button key={s.id} onClick={() => setSection(s.id)} title={s.hint}
              className={`flex items-center gap-1 px-2 py-1 rounded-md text-[10px] font-semibold ${section === s.id ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>
              <Icon className="w-3 h-3" /> {s.label}
            </button>
          )
        })}
      </div>

      {searching && <div className="flex items-center gap-2 text-[11px] text-ink-400 py-3"><Loader2 className="w-3.5 h-3.5 animate-spin" /> Searching Hugging Face…</div>}
      {!searching && searchError && <p className="text-[11px] text-rose-300 py-2">Could not reach Hugging Face: {searchError}</p>}
      {!searching && !searchError && rows.length === 0 && (
        <p className="text-[11px] text-ink-500 py-2">Nothing matched. Try a family name (Qwen3.8, LFM2.5, Hy-MT2) or the word GGUF.</p>
      )}

      <div className="grid gap-2 md:grid-cols-2">
        {rows.map((m) => {
          const dl = downloadFor(m.id)
          const running = dl && ['running', 'queued', 'installing'].includes(dl.state)
          const Icon = SECTION_ICON[m.section] || FileBox
          return (
            <button key={m.id} onClick={() => void openModel(m.id)}
              className="rounded-xl border border-ink-800 bg-ink-950 p-2.5 text-left hover:border-signal-500/60 min-w-0">
              <div className="flex items-start gap-2 min-w-0">
                <Icon className="w-3.5 h-3.5 text-signal-400 shrink-0 mt-0.5" />
                <div className="flex-1 min-w-0">
                  <div className="text-[12px] font-semibold text-white break-words">{m.name}</div>
                  <div className="text-[10px] text-ink-500 break-all">{m.author}</div>
                </div>
                {m.generation && <Badge tone="violet">{m.generation}</Badge>}
              </div>
              <div className="flex flex-wrap items-center gap-1 mt-1.5">
                {m.gguf && <Badge tone="emerald">GGUF</Badge>}
                {m.size && <Badge tone="ink">{m.size}</Badge>}
                {m.moe && <Badge tone="violet">MoE</Badge>}
                {m.active_b > 0 && <Badge tone="emerald" title="Only this much of the model runs per word">{m.active_b}B active</Badge>}
                <Badge tone="ink"><Download className="w-2.5 h-2.5 mr-0.5" />{count(m.downloads)}</Badge>
                {dl?.state === 'done' && <Badge tone="emerald">Installed</Badge>}
              </div>
              {running && dl && <div className="mt-1.5"><Bar percent={dl.percent} /></div>}
              <div className="text-[10px] text-ink-500 mt-1.5 line-clamp-2">{m.reason}</div>
            </button>
          )
        })}
      </div>
    </Card>
  )
}
