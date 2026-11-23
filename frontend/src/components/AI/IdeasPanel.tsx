import React, { useEffect, useState } from 'react'
import { Copy, Download, Lightbulb, Music, Palette, Plus, ScrollText, Type } from 'lucide-react'
import { assetDrag, downloadText } from '../../lib/assets'
import type { AiBrief } from '../../lib/ai'
import { LANGUAGES, useAiJob } from '../../lib/ai'
import { useTaskLabel } from '../../lib/aiContext'
import { getJSON } from '../../lib/api'
import { copyPlain } from '../../lib/links'
import { toast } from '../../lib/toast'
import { Badge, Field, JobStatus, inputCls, selectCls } from './aiUi'
import { Select } from '../Select'

interface Idea {
  title: string
  hook: string
  concept: string
  outline: string[]
  on_screen_text: string[]
  cta: string
  music_style: string
  look: string
  difficulty: 'easy' | 'medium' | 'hard'
}
interface Expanded { script: string; shots: { seconds: number; shows: string; text: string }[] }
interface Pack { titles: string[]; hooks: string[]; post_text: string; hashtags: string[]; thumbnail_prompt: string; tips: string[]; model: string | null }

interface Props {
  brief: AiBrief | null
  transcript: string
  onMakeMusic: (styleId: string) => void
  onApplyLook: (lookId: string) => void
  onAddTitle: (text: string) => void
  onMakeImage: (prompt: string) => void
  onOpenModels: () => void
}

/** An idea (and its script, once written) as plain text. */
const ideaText = (idea: Idea, script?: Expanded) =>
  [
    idea.title, idea.hook, '', idea.concept, '', ...idea.outline.map((o, k) => `${k + 1}. ${o}`),
    ...(idea.on_screen_text.length ? ['', 'On-screen text:', ...idea.on_screen_text.map((t) => `- ${t}`)] : []),
    ...(idea.cta ? ['', `Ending: ${idea.cta}`] : []),
    ...(script ? ['', 'Voice-over:', script.script, '', 'Shots:', ...script.shots.map((s) => `${s.seconds}s  ${s.shows}${s.text ? ` - "${s.text}"` : ''}`)] : []),
  ].join('\n')

const copy = async (text: string) => ((await copyPlain(text)) ? toast.success('Copied') : toast.error('Could not copy'))
const DIFF: Record<string, 'emerald' | 'amber' | 'rose'> = { easy: 'emerald', medium: 'amber', hard: 'rose' }

const CopyLine: React.FC<{ label: string; text: string }> = ({ label, text }) => (
  <div className="flex items-start gap-2 text-[11px]">
    <div className="flex-1 min-w-0"><span className="text-ink-500">{label}: </span><span className="text-ink-200 break-words" dir="auto">{text}</span></div>
    <button onClick={() => void copy(text)} className="p-1 rounded hover:bg-white/10 text-ink-400 shrink-0" aria-label={`Copy ${label}`}><Copy className="w-3 h-3" /></button>
  </div>
)

/** Video ideas for a topic, scripts for them, and posting material for the video that is open. */
export const IdeasPanel: React.FC<Props> = ({ brief, transcript, onMakeMusic, onApplyLook, onAddTitle, onMakeImage, onOpenModels }) => {
  const engine = useTaskLabel('ideas')
  const [platforms, setPlatforms] = useState<{ id: string; label: string }[]>([])
  const [topic, setTopic] = useState('')
  const [platform, setPlatform] = useState('tiktok')
  const [tone, setTone] = useState('')
  const [language, setLanguage] = useState('en')
  const [count, setCount] = useState(4)
  const [ideas, setIdeas] = useState<Idea[]>([])
  const [expanded, setExpanded] = useState<Record<number, Expanded>>({})
  const [pack, setPack] = useState<Pack | null>(null)
  const ideasJob = useAiJob<{ ideas: Idea[] }>()
  const expandJob = useAiJob<Expanded>()
  const packJob = useAiJob<Pack>()
  const [expanding, setExpanding] = useState<number | null>(null)

  useEffect(() => {
    getJSON<{ id: string; label: string }[]>('/api/ai/ideas/platforms').then(setPlatforms).catch(() => undefined)
  }, [])

  const run = async () => {
    const res = await ideasJob.run('/api/ai/ideas', { topic, platform, tone, language, count, context: brief?.summary || '' })
    if (res) { setIdeas(res.ideas); setExpanded({}) }
  }
  const expand = async (i: number) => {
    setExpanding(i)
    const res = await expandJob.run('/api/ai/ideas/expand', { idea: ideas[i], language, platform })
    setExpanding(null)
    if (res) setExpanded((e) => ({ ...e, [i]: res }))
  }
  const makePack = async () => {
    const res = await packJob.run('/api/ai/pack', { brief, transcript, platform, language })
    if (res) setPack(res)
  }

  return (
    <div className="space-y-3">
      {!engine.label && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
          No writing model is set up. <button className="underline font-semibold" onClick={onOpenModels}>Open AI Models</button> to download one (LFM2.5 is quick and small) or add a provider.
        </div>
      )}
      <Field label="What is the video about?">
        <textarea className={`${inputCls} h-16`} value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="e.g. my grandmother's saffron tea recipe" maxLength={300} />
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Field label="Where will it be posted?">
          <Select className={selectCls} value={platform} onChange={setPlatform} ariaLabel="Where will it be posted?" options={platforms.map((p) => ({ value: p.id, label: p.label }))} />
        </Field>
        <Field label="Write in">
          <Select className={selectCls} value={language} onChange={setLanguage} ariaLabel="Write in" options={LANGUAGES.map((l) => ({ value: l.code, label: l.name }))} />
        </Field>
        <Field label="Tone (optional)"><input className={inputCls} value={tone} onChange={(e) => setTone(e.target.value)} placeholder="funny, calm, dramatic…" maxLength={60} /></Field>
        <Field label="How many ideas">
          <Select className={selectCls} value={count} onChange={setCount} ariaLabel="How many ideas" options={[3, 4, 5, 6].map((n) => ({ value: n, label: String(n) }))} />
        </Field>
      </div>
      <button onClick={() => void run()} disabled={!topic.trim() || ideasJob.running || !engine.label} className="w-full py-2 rounded-lg cta text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
        <Lightbulb className="w-4 h-4" /> <span className="whitespace-nowrap">Give me ideas</span>{engine.label ? <span className="font-normal opacity-70 min-w-0 truncate">· {engine.label}</span> : null}
      </button>
      <JobStatus job={ideasJob} onDismiss={ideasJob.clearError} />
      {ideas.length > 0 && (
        <button onClick={() => downloadText('video-ideas.txt', ideas.map((x, k) => ideaText(x, expanded[k])).join('\n\n----------------\n\n'))} className="w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200 text-[11px] flex items-center justify-center gap-1.5"><Download className="w-3.5 h-3.5" /> Download all {ideas.length} ideas</button>
      )}

      {ideas.map((idea, i) => (
        <article key={i} className="tile rounded-xl p-3 space-y-2">
          <div className="flex items-start gap-2">
            <h4 className="flex-1 text-sm font-bold text-white break-words" dir="auto">{idea.title}</h4>
            <Badge tone={DIFF[idea.difficulty]}>{idea.difficulty}</Badge>
          </div>
          <p className="text-[12px] text-amber-200 italic break-words" dir="auto">“{idea.hook}”</p>
          <p className="text-[11px] text-ink-300 leading-relaxed break-words" dir="auto">{idea.concept}</p>
          {idea.outline.length > 0 && (
            <ol className="list-decimal pl-4 text-[11px] text-ink-400 space-y-0.5" dir="auto">{idea.outline.map((o, k) => <li key={k}>{o}</li>)}</ol>
          )}
          {idea.on_screen_text.length > 0 && (
            <div className="flex flex-wrap gap-1">{idea.on_screen_text.map((t, k) => (
              <button key={k} onClick={() => onAddTitle(t)} {...assetDrag({ type: 'title', text: t })} className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200 cursor-grab" title="Click to add as a title at the playhead, or drag it onto the timeline"><Type className="w-3 h-3" />{t}</button>
            ))}</div>
          )}
          {idea.cta && <p className="text-[10px] text-ink-500">Ending: {idea.cta}</p>}
          <div className="flex flex-wrap gap-1.5 pt-1">
            <button onClick={() => onMakeMusic(idea.music_style)} className="flex items-center gap-1 px-2 py-1 rounded-md bg-fuchsia-500/15 hover:bg-fuchsia-500/25 text-fuchsia-200 text-[10px] font-semibold"><Music className="w-3 h-3" /> Music: {idea.music_style.replace(/_/g, ' ')}</button>
            {idea.look !== 'none' && <button onClick={() => onApplyLook(idea.look)} className="flex items-center gap-1 px-2 py-1 rounded-md bg-sky-500/15 hover:bg-sky-500/25 text-sky-200 text-[10px] font-semibold"><Palette className="w-3 h-3" /> Look: {idea.look}</button>}
            <button onClick={() => void expand(i)} disabled={expanding === i} className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-ink-200 text-[10px] font-semibold disabled:opacity-50"><ScrollText className="w-3 h-3" /> {expanded[i] ? 'Rewrite script' : 'Write the script'}</button>
            <button onClick={() => void copy(ideaText(idea, expanded[i]))} className="p-1 rounded-md hover:bg-white/10 text-ink-400" aria-label="Copy idea"><Copy className="w-3.5 h-3.5" /></button>
            <button onClick={() => downloadText(`${idea.title.slice(0, 40).trim() || 'idea'}.txt`, ideaText(idea, expanded[i]))} className="p-1 rounded-md hover:bg-white/10 text-ink-400" aria-label="Download idea" title="Download as a text file"><Download className="w-3.5 h-3.5" /></button>
          </div>
          {expanding === i && <JobStatus job={expandJob} onDismiss={expandJob.clearError} />}
          {expanded[i] && (
            <div className="rounded-lg bg-ink-950 border border-ink-800 p-2.5 space-y-2">
              <div className="flex items-center"><span className="eyebrow flex-1">Voice-over</span><button onClick={() => void copy(expanded[i].script)} className="text-ink-400 hover:text-white" aria-label="Copy script"><Copy className="w-3 h-3" /></button></div>
              <p className="text-[11px] text-ink-200 whitespace-pre-wrap leading-relaxed" dir="auto">{expanded[i].script}</p>
              <div className="eyebrow">Shots</div>
              <ul className="space-y-1">
                {expanded[i].shots.map((s, k) => (
                  <li key={k} className="text-[11px] text-ink-300 flex gap-2"><span className="font-mono text-ink-500 w-8 shrink-0">{s.seconds}s</span><span className="min-w-0 break-words" dir="auto">{s.shows}{s.text ? <b className="text-amber-200"> — “{s.text}”</b> : null}</span></li>
                ))}
              </ul>
            </div>
          )}
        </article>
      ))}

      <div className="border-t border-ink-800 pt-3">
        <h4 className="text-xs font-bold text-white mb-1">Posting material for my video</h4>
        <p className="text-[11px] text-ink-500 mb-2">Titles, opening lines, a caption and hashtags written from what the video actually shows and says.</p>
        <button onClick={() => void makePack()} disabled={packJob.running || (!brief && !transcript) || !engine.label} className="w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-100 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50">
          <Plus className="w-3.5 h-3.5" /> Write titles & hashtags
        </button>
        {!brief && !transcript && <p className="text-[10px] text-ink-500 mt-1.5">Needs the Analyze tab's AI read, or a transcript (use Transcribe).</p>}
        <JobStatus job={packJob} onDismiss={packJob.clearError} />
        {pack && (
          <div className="mt-2 rounded-xl border border-ink-800 bg-ink-950 p-3 space-y-1.5">
            {pack.titles.map((t, k) => <CopyLine key={k} label={`Title ${k + 1}`} text={t} />)}
            {pack.hooks.map((t, k) => <CopyLine key={k} label={`Opening ${k + 1}`} text={t} />)}
            <CopyLine label="Caption" text={pack.post_text} />
            <CopyLine label="Hashtags" text={pack.hashtags.map((h) => `#${h}`).join(' ')} />
            <div className="flex items-center gap-2 text-[11px]"><span className="text-ink-500">Thumbnail idea:</span><span className="text-ink-300 flex-1 min-w-0 break-words">{pack.thumbnail_prompt}</span><button onClick={() => onMakeImage(pack.thumbnail_prompt)} className="text-sky-300 hover:text-sky-200 text-[10px] shrink-0">Draw it</button></div>
            {pack.tips.length > 0 && <ul className="list-disc pl-4 text-[11px] text-ink-400 space-y-0.5 pt-1">{pack.tips.map((t, k) => <li key={k}>{t}</li>)}</ul>}
            <button onClick={() => downloadText('posting-material.txt', [...pack.titles.map((t, k) => `Title ${k + 1}: ${t}`), ...pack.hooks.map((t, k) => `Opening ${k + 1}: ${t}`), '', pack.post_text, '', pack.hashtags.map((h) => `#${h}`).join(' ')].join('\n'))} className="flex items-center gap-1 text-[10px] text-sky-300 hover:text-sky-200"><Download className="w-3 h-3" /> Download as a text file</button>
            <p className="text-[10px] text-ink-600">Written by {pack.model}</p>
          </div>
        )}
      </div>
    </div>
  )
}
