import React, { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowUp, Eye, Loader2, Plus, Save, Sparkles, Trash2, Wand2 } from 'lucide-react'
import type { CustomFxNode, EditState } from '../../types'
import { DEFAULT_ADJUST } from '../../types'
import { useAiJob } from '../../lib/ai'
import { useTaskLabel } from '../../lib/aiContext'
import { getJSON, postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Section } from '../ui'
import { Select } from '../Select'
import { Badge, JobStatus, inputCls, selectCls } from './aiUi'

interface NodeParam { id: string; type: 'number' | 'color'; min?: number; max?: number; default: number | string; label?: string }
interface NodeSpec { id: string; name: string; group: string; hint: string; params: NodeParam[] }
interface Recipe { name: string; look: string; look_strength: number; adjust: Record<string, number>; effects: Record<string, number>; custom_fx: CustomFxNode[]; transition: string }
interface Saved extends Recipe { id: string }
interface Created { recipe: Recipe; engine: 'ai' | 'rules'; model: string | null; error: string | null }

interface Props {
  edit: EditState
  onEditPatch: (patch: Partial<EditState>) => void
  videoPath: string | null
  currentTime: number
}

const stepFor = (p: NodeParam) => {
  const lo = p.min ?? 0
  const hi = p.max ?? 1
  if (Number.isInteger(lo) && Number.isInteger(hi) && Number.isInteger(p.default as number)) return 1
  return Math.pow(10, Math.floor(Math.log10((hi - lo) / 100)))
}

const recipeOf = (edit: EditState): Recipe => ({
  name: 'My effect', look: edit.look, look_strength: edit.lookStrength, adjust: edit.adjust as unknown as Record<string, number>,
  effects: edit.effects, custom_fx: edit.customFx, transition: edit.transition,
})

/** Create effects: describe a look to the AI, or build one from effect nodes; save it as "My effect". */
export const CustomEffects: React.FC<Props> = ({ edit, onEditPatch, videoPath, currentTime }) => {
  const engine = useTaskLabel('effects')
  const [nodes, setNodes] = useState<NodeSpec[]>([])
  const [saved, setSaved] = useState<Saved[]>([])
  const [prompt, setPrompt] = useState('')
  const [created, setCreated] = useState<Created | null>(null)
  const [preview, setPreview] = useState<string>('')
  const [previewing, setPreviewing] = useState(false)
  const [live, setLive] = useState(false)
  const job = useAiJob<Created>()
  const timer = useRef<number>(0)

  const loadSaved = useCallback(() => getJSON<Saved[]>('/api/ai/effects/saved').then(setSaved).catch(() => undefined), [])
  useEffect(() => {
    getJSON<NodeSpec[]>('/api/ai/effects/nodes').then(setNodes).catch(() => undefined)
    void loadSaved()
  }, [loadSaved])

  const spec = (type: string) => nodes.find((n) => n.id === type)

  const render = useCallback(async (recipe: Recipe) => {
    if (!videoPath) return
    setPreviewing(true)
    try {
      const res = await postJSON<{ url: string }>('/api/ai/effects/preview', { video_path: videoPath, time: currentTime, recipe })
      setPreview(`${res.url}&v=${Date.now()}`)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not render the preview')
    } finally {
      setPreviewing(false)
    }
  }, [videoPath, currentTime])

  // Live preview: re-render shortly after the settings stop changing.
  useEffect(() => {
    if (!live) return
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => void render(recipeOf(edit)), 700)
    return () => window.clearTimeout(timer.current)
  }, [live, edit.customFx, edit.look, edit.lookStrength, edit.adjust, edit.effects, render, edit])

  const apply = (r: Recipe) =>
    onEditPatch({
      look: r.look, lookStrength: r.look_strength, adjust: { ...DEFAULT_ADJUST, ...r.adjust }, effects: r.effects,
      customFx: r.custom_fx, transition: r.transition,
    })

  const create = async () => {
    const res = await job.run('/api/ai/effects/create', { prompt, language: 'en' })
    if (res) setCreated(res)
  }

  const save = async (r: Recipe, name?: string) => {
    await postJSON('/api/ai/effects/saved', { recipe: r, name: name || r.name })
    toast.success('Saved to My effects')
    void loadSaved()
  }
  const removeSaved = async (id: string) => {
    await fetch(`/api/ai/effects/saved/${id}`, { method: 'DELETE' })
    void loadSaved()
  }

  const addNode = (type: string) => {
    const s = spec(type)
    if (!s) return
    const params = Object.fromEntries(s.params.map((p) => [p.id, p.default]))
    onEditPatch({ customFx: [...edit.customFx, { type, params }].slice(0, 8) })
  }
  const setParam = (i: number, key: string, value: number | string) =>
    onEditPatch({ customFx: edit.customFx.map((n, k) => (k === i ? { ...n, params: { ...n.params, [key]: value } } : n)) })
  const move = (i: number, d: -1 | 1) => {
    const next = [...edit.customFx]
    const j = i + d
    if (j < 0 || j >= next.length) return
    ;[next[i], next[j]] = [next[j], next[i]]
    onEditPatch({ customFx: next })
  }
  const groups = Array.from(new Set(nodes.map((n) => n.group)))

  const summary = (r: Recipe) => [
    r.look !== 'none' ? `look: ${r.look}` : '', ...Object.keys(r.effects), ...r.custom_fx.map((n) => spec(n.type)?.name || n.type),
    ...(Object.keys(r.adjust).length ? ['colour tweaks'] : []),
  ].filter(Boolean)

  return (
    <>
      <Section icon={<Sparkles className="w-4 h-4" />} title="Create an effect with AI" accent="text-fuchsia-300">
        <p className="text-[11px] text-ink-500 mt-1 leading-relaxed">Describe the feeling. The AI combines the studio's looks, effects and effect nodes: it can only use things that really render.</p>
        <textarea className={`${inputCls} h-16 mt-2`} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="a dreamy 80s VHS memory with a warm glow" maxLength={300} />
        <button onClick={() => void create()} disabled={!prompt.trim() || job.running} className="mt-2 w-full py-1.5 rounded-lg cta text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
          <Wand2 className="w-3.5 h-3.5" /> <span className="whitespace-nowrap">Create effect</span>{engine.label ? <span className="font-normal opacity-80 min-w-0 truncate">· {engine.label}</span> : <span className="font-normal opacity-80 min-w-0 truncate">· keyword mode</span>}
        </button>
        <JobStatus job={job} onDismiss={job.clearError} />
        {created && (
          <div className="mt-2 rounded-xl border border-fuchsia-500/30 bg-fuchsia-500/5 p-2.5">
            <div className="text-xs font-bold text-white break-words" dir="auto">{created.recipe.name}</div>
            <div className="flex flex-wrap gap-1 mt-1.5">{summary(created.recipe).map((t) => <Badge key={t} tone="violet">{t}</Badge>)}</div>
            <p className="text-[10px] text-ink-500 mt-1.5">{created.engine === 'ai' ? `Designed by ${created.model}.` : 'Made from keywords (no writing model available).'}{created.error && created.engine === 'rules' ? ` ${created.error}` : ''}</p>
            <div className="flex gap-1.5 mt-2">
              <button onClick={() => { apply(created.recipe); toast.success('Effect applied') }} className="flex-1 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold">Apply to my video</button>
              <button onClick={() => void render(created.recipe)} disabled={!videoPath || previewing} className="px-2.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200 text-[11px] flex items-center gap-1 disabled:opacity-50"><Eye className="w-3.5 h-3.5" /> Preview</button>
              <button onClick={() => void save(created.recipe)} className="px-2.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200 text-[11px] flex items-center gap-1"><Save className="w-3.5 h-3.5" /> Save</button>
            </div>
          </div>
        )}
      </Section>

      <Section icon={<Wand2 className="w-4 h-4" />} title="Effect nodes" accent="text-sky-300" right={<span className="text-[10px] text-ink-500">{edit.customFx.length}/8</span>}>
        <p className="text-[11px] text-ink-500 mt-1 leading-relaxed">Stack your own effects. They run in this order, after the look and effects above.</p>
        <div className="space-y-2 mt-2">
          {edit.customFx.map((n, i) => {
            const s = spec(n.type)
            if (!s) return null
            return (
              <div key={i} className="rounded-xl border border-ink-800 bg-ink-925 p-2.5">
                <div className="flex items-center gap-1">
                  <span className="text-xs font-semibold text-ink-100 flex-1 min-w-0 truncate" title={s.hint}>{i + 1}. {s.name}</span>
                  <button onClick={() => move(i, -1)} disabled={i === 0} className="p-1 text-ink-500 hover:text-white disabled:opacity-30" aria-label="Move up"><ArrowUp className="w-3 h-3" /></button>
                  <button onClick={() => move(i, 1)} disabled={i === edit.customFx.length - 1} className="p-1 text-ink-500 hover:text-white disabled:opacity-30" aria-label="Move down"><ArrowDown className="w-3 h-3" /></button>
                  <button onClick={() => onEditPatch({ customFx: edit.customFx.filter((_, k) => k !== i) })} className="p-1 text-ink-500 hover:text-rose-400" aria-label="Remove effect"><Trash2 className="w-3 h-3" /></button>
                </div>
                <div className="text-[10px] text-ink-500">{s.hint}</div>
                {s.params.map((p) => p.type === 'color' ? (
                  <label key={p.id} className="flex items-center justify-between text-[11px] text-ink-400 mt-2 capitalize">{p.id}
                    <input type="color" value={String(n.params[p.id] ?? p.default)} onChange={(e) => setParam(i, p.id, e.target.value)} className="w-10 h-6 rounded bg-transparent border border-ink-700" />
                  </label>
                ) : (
                  <label key={p.id} className="block text-[11px] text-ink-400 mt-2">
                    <span className="flex justify-between"><span>{p.label || p.id}</span><span className="font-mono text-ink-300">{Number(n.params[p.id] ?? p.default).toFixed(stepFor(p) < 1 ? 2 : 0)}</span></span>
                    <input type="range" min={p.min} max={p.max} step={stepFor(p)} value={Number(n.params[p.id] ?? p.default)} onChange={(e) => setParam(i, p.id, parseFloat(e.target.value))} className="w-full accent-sky-500" />
                  </label>
                ))}
              </div>
            )
          })}
        </div>
        <div className="flex items-center gap-2 mt-2">
          <Plus className="w-3.5 h-3.5 text-ink-500" />
          <Select className={selectCls} value="" onChange={addNode} disabled={edit.customFx.length >= 8} ariaLabel="Add an effect node" placeholder="Add an effect…"
            options={groups.flatMap((g) => nodes.filter((n) => n.group === g).map((n) => ({ value: n.id, label: n.name, group: g })))} />
        </div>

        <div className="mt-3 flex items-center gap-2">
          <button onClick={() => void render(recipeOf(edit))} disabled={!videoPath || previewing} className="flex-1 py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-100 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50">
            {previewing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Eye className="w-3.5 h-3.5" />} Preview this frame
          </button>
          <label className="flex items-center gap-1 text-[10px] text-ink-400 cursor-pointer"><input type="checkbox" className="accent-sky-500" checked={live} onChange={(e) => setLive(e.target.checked)} /> Live</label>
        </div>
        {preview && <img src={preview} alt="Effect preview" className="mt-2 w-full rounded-lg border border-ink-800" />}
        <p className="text-[10px] text-ink-600 mt-1">The preview is rendered by the same engine as the export, so it is exact. The player itself shows only the basic looks.</p>
        {edit.customFx.length > 0 && (
          <button onClick={() => void save(recipeOf(edit), window.prompt('Name this effect', 'My effect') || undefined)} className="mt-2 w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-100 text-[11px] flex items-center justify-center gap-1.5"><Save className="w-3.5 h-3.5" /> Save the whole look as “My effect”</button>
        )}
      </Section>

      {saved.length > 0 && (
        <Section icon={<Save className="w-4 h-4" />} title="My effects" accent="text-amber-300">
          <div className="space-y-1.5 mt-2">
            {saved.map((s) => (
              <div key={s.id} className="flex items-center gap-2 rounded-lg border border-ink-800 bg-ink-925 px-2.5 py-1.5">
                <div className="flex-1 min-w-0"><div className="text-[11px] font-semibold text-ink-100 truncate" dir="auto">{s.name}</div><div className="text-[10px] text-ink-500 truncate">{summary(s).join(' · ')}</div></div>
                <button onClick={() => { apply(s); toast.success(`Applied “${s.name}”`) }} className="px-2 py-1 rounded bg-signal-600 hover:bg-signal-500 text-white text-[10px] font-semibold">Apply</button>
                <button onClick={() => void removeSaved(s.id)} className="p-1 text-ink-500 hover:text-rose-400" aria-label={`Delete ${s.name}`}><Trash2 className="w-3 h-3" /></button>
              </div>
            ))}
          </div>
        </Section>
      )}
    </>
  )
}
