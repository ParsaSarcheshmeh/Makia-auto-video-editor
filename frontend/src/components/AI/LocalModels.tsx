import React, { useMemo, useState } from 'react'
import { Brain, Cpu, Download, Eye, HardDrive, Image as ImageIcon, Languages, Mic, Music, Scissors, Sparkles, Star, Trash2, Volume2, Wrench, X } from 'lucide-react'
import type { AiModel } from '../../lib/ai'
import { fmtBytes } from '../../lib/ai'
import { toast } from '../../lib/toast'
import { Badge, Bar, Card } from './aiUi'
import { PlacementView, UseFor } from './ModelBits'

const GROUPS: { id: string; label: string; match: (m: AiModel) => boolean; Icon: typeof Mic }[] = [
  { id: 'speech', label: 'Speech to text', match: (m) => m.runtime === 'whisper' || m.runtime === 'sherpa', Icon: Mic },
  { id: 'text', label: 'Writing & checking text', match: (m) => m.runtime === 'llama' && !m.tasks.includes('vision') && !m.tasks.includes('watch') && !(m.tasks.length === 1 && m.tasks[0] === 'translate'), Icon: Brain },
  { id: 'translate', label: 'Translation', match: (m) => m.runtime === 'llama' && m.tasks.length === 1 && m.tasks[0] === 'translate', Icon: Languages },
  { id: 'vision', label: 'Video understanding', match: (m) => m.runtime === 'llama' && (m.tasks.includes('vision') || m.tasks.includes('watch')), Icon: Eye },
  { id: 'music', label: 'Music', match: (m) => m.runtime === 'acestep' || m.runtime === 'audiocpp', Icon: Music },
  { id: 'image', label: 'Images', match: (m) => m.runtime === 'sd', Icon: ImageIcon },
  { id: 'improve', label: 'Video improvement engines', match: (m) => m.runtime === 'ncnn', Icon: Sparkles },
  { id: 'sound', label: 'Sound cleanup', match: (m) => m.runtime === 'dsp', Icon: Volume2 },
  { id: 'helpers', label: 'Editing helpers', match: (m) => m.runtime === 'onnx', Icon: Scissors },
  { id: 'tools', label: 'Engines & tools', match: (m) => m.runtime === 'tool', Icon: Wrench },
]

const FIT: Record<AiModel['fit'], { tone: 'emerald' | 'amber' | 'rose'; text: string; title: string }> = {
  gpu: { tone: 'emerald', text: 'Fits the GPU', title: 'All of it fits in free video memory: fastest' },
  mixed: { tone: 'amber', text: 'GPU + RAM', title: 'Part of the model sits in system RAM. Fine for mixture-of-experts models, slower for others.' },
  no: { tone: 'rose', text: 'Too big', title: 'Not enough GPU memory and RAM together' },
}

/** The tone and words of the fit badge for one model: a mixture-of-experts model that spills into RAM is the good case. */
function fitBadge(m: AiModel): { tone: 'emerald' | 'amber' | 'rose'; text: string; title: string } {
  const p = m.placement
  if (!p) return FIT[m.fit]
  const title = p.notes.length ? p.notes.join(' ') : p.headline
  if (p.mode === 'moe') return { tone: 'emerald', text: 'Experts in RAM', title }
  if (p.mode === 'stream') return { tone: 'amber', text: p.moe ? 'Experts in RAM + disk' : 'Streams from disk', title }
  if (p.mode === 'split') return { tone: 'amber', text: 'GPU + RAM', title }
  if (p.mode === 'cpu') return { tone: 'amber', text: 'Processor only', title }
  return { ...FIT[m.fit], title }
}

interface Props {
  models: AiModel[]
  owner: boolean
  onChanged: () => void
}

export const LocalModels: React.FC<Props> = ({ models, owner, onChanged }) => {
  const [only, setOnly] = useState<'all' | 'installed'>('all')
  const grouped = useMemo(
    () => GROUPS.map((g) => ({ ...g, items: models.filter((m) => g.match(m) && (only === 'all' || m.installed)) })).filter((g) => g.items.length),
    [models, only],
  )

  const install = async (m: AiModel) => {
    const res = await fetch(`/api/ai/models/${m.id}/install`, { method: 'POST' })
    if (!res.ok) toast.error((await res.json().catch(() => ({}))).detail || 'Could not start the download')
    onChanged()
  }
  const cancel = async (m: AiModel) => {
    await fetch(`/api/ai/models/${m.id}/cancel`, { method: 'POST' })
    onChanged()
  }
  const remove = async (m: AiModel) => {
    if (!window.confirm(`Delete ${m.name} from this computer? You can download it again later.`)) return
    const res = await fetch(`/api/ai/models/${m.id}`, { method: 'DELETE' })
    if (res.ok) toast.success(`Removed ${m.name}`)
    onChanged()
  }

  return (
    <Card
      title={<><HardDrive className="w-4 h-4 text-emerald-400" /> Models on this computer</>}
      right={
        <div className="flex gap-1">
          {(['all', 'installed'] as const).map((k) => (
            <button key={k} onClick={() => setOnly(k)} className={`px-2 py-0.5 rounded-md text-[10px] font-semibold ${only === k ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>
              {k === 'all' ? 'All' : 'Installed'}
            </button>
          ))}
        </div>
      }
    >
      <p className="text-[11px] text-ink-400 leading-relaxed mb-3">
        These run on your own GPU and RAM: nothing is sent anywhere. Downloads resume if the connection drops. Models marked <b>GPU + RAM</b> keep
        part of their weights in system memory; for mixture-of-experts models that costs little speed, because only a few experts work on each word.
      </p>
      {grouped.length === 0 && <p className="text-[11px] text-ink-500">Nothing installed yet.</p>}
      <div className="space-y-5">
        {grouped.map((g) => (
          <div key={g.id}>
            <h4 className="eyebrow flex items-center gap-1.5 mb-2"><g.Icon className="w-3.5 h-3.5 text-signal-400" /> {g.label}</h4>
            <div className="grid gap-2 md:grid-cols-2">
              {g.items.map((m) => {
                const dl = m.download
                const running = dl && (dl.state === 'running' || dl.state === 'queued' || dl.state === 'installing')
                const fit = fitBadge(m)
                return (
                  <div key={m.id} className={`rounded-xl border p-3 min-w-0 ${m.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-ink-800 bg-ink-950'}`}>
                    <div className="flex items-start gap-2 min-w-0">
                      <div className="flex-1 min-w-0">
                        <div className="font-semibold text-[13px] text-white flex items-center gap-1.5 flex-wrap">
                          {m.recommended && <Star className="w-3 h-3 text-amber-400 fill-amber-400 shrink-0" aria-label="Recommended" />}
                          <span className="break-words">{m.name}</span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1 mt-1">
                          <Badge tone="ink">{m.size_gb >= 1 ? `${m.size_gb.toFixed(1)} GB` : `${Math.round(m.size_gb * 1000)} MB`}</Badge>
                          {m.moe && <Badge tone="violet" title={m.active_b ? `${m.active_b}B parameters active per word` : 'Mixture of experts: only a few experts work on each word'}>MoE {m.active_b ? `· ${m.active_b}B active` : ''}</Badge>}
                          {(m.runtime === 'llama' || m.runtime === 'sd') && <Badge tone={fit.tone} title={fit.title}><Cpu className="w-3 h-3 mr-1" />{fit.text}</Badge>}
                          {m.installed && (m.external_app ? <Badge tone="sky" title="This file belongs to another program; the studio runs it where it is and never deletes it">From {m.external_app}</Badge> : <Badge tone="emerald">{m.external ? 'Already on this computer' : 'Installed'}</Badge>)}
                          {!m.languages.includes('*') && <Badge tone="sky" title="Official languages">{m.languages.slice(0, 4).join(' ')}{m.languages.length > 4 ? '…' : ''}</Badge>}
                        </div>
                      </div>
                    </div>
                    <p className="text-[11px] text-ink-400 leading-snug mt-2">{m.note}</p>
                    {m.runtime === 'llama' && m.placement && (m.installed || m.moe) && <PlacementView placement={m.placement} />}
                    {m.runtime === 'llama' && <UseFor model={m} owner={owner} />}
                    {running && dl?.build && (
                      <div className="mt-2.5">
                        <div className="flex justify-between text-[10px] text-ink-400 mb-1 gap-2">
                          <span className="truncate">{dl.message || 'starting…'}</span><span>{Math.round(dl.percent)}%</span>
                        </div>
                        <Bar percent={Math.max(4, dl.percent)} />
                        {dl.log && dl.log.length > 0 && <pre className="mt-1.5 max-h-20 overflow-hidden text-[9px] leading-tight text-ink-500 whitespace-pre-wrap break-all">{dl.log.slice(-3).join('\n')}</pre>}
                      </div>
                    )}
                    {running && dl && !dl.build && (
                      <div className="mt-2.5">
                        <div className="flex justify-between text-[10px] text-ink-400 mb-1">
                          <span>{fmtBytes(dl.done_bytes)} of {fmtBytes(dl.total_bytes)}</span>
                          <span>{dl.speed ? `${fmtBytes(dl.speed)}/s` : 'starting…'} · {Math.round(dl.percent)}%</span>
                        </div>
                        <Bar percent={dl.percent} />
                      </div>
                    )}
                    {dl?.state === 'error' && <p className="text-[11px] text-rose-300 mt-2 break-words">{dl.build ? `Build stopped: ${dl.error}` : `Download stopped: ${dl.error}. Press Download to continue.`}</p>}
                    {owner && !m.custom && (
                      <div className="flex gap-1.5 mt-2.5">
                        {!m.installed && !running && (
                          <button onClick={() => void install(m)} disabled={m.fit === 'no'} className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:opacity-40">
                            <Download className="w-3 h-3" /> {m.build ? (dl?.state === 'error' || dl?.state === 'cancelled' ? 'Try again' : 'Build here') : dl?.state === 'error' || dl?.state === 'cancelled' ? 'Resume' : 'Download'} · {m.missing_gb >= 1 ? `${m.missing_gb.toFixed(1)} GB` : `${Math.round(m.missing_gb * 1000)} MB`}
                          </button>
                        )}
                        {running && (
                          <button onClick={() => void cancel(m)} className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200"><X className="w-3 h-3" /> Cancel</button>
                        )}
                        {m.installed && !m.build && !m.external && (m.size_gb > 0.5 || m.runtime === 'tool' || m.runtime === 'onnx') && (
                          <button onClick={() => void remove(m)} className="ml-auto flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-ink-400 hover:text-rose-300 hover:bg-rose-500/10"><Trash2 className="w-3 h-3" /> Delete</button>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        ))}
      </div>
    </Card>
  )
}
