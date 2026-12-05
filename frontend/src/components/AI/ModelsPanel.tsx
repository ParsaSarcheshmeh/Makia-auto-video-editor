import React, { useEffect, useState } from 'react'
import { AlertTriangle, Brain, Cpu, Gauge, Loader2, Power, RefreshCw, Route } from 'lucide-react'
import type { AiOverview, AiProvider, AiRoute, AiTask } from '../../lib/ai'
import { useAi } from '../../lib/aiContext'
import { postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Badge, Bar, Card, inputCls, selectCls } from './aiUi'
import { Select } from '../Select'
import { DetectedCard } from './DetectedCard'
import { DiscoverCard } from './DiscoverCard'
import { GatewayCard } from './GatewayCard'
import { HuggingFaceBrowser } from './HuggingFaceBrowser'
import { LocalModels } from './LocalModels'
import { ProviderCard } from './ProviderCard'
import { SetupCard } from './SetupCard'

/** The language the studio is set to (App keeps it in this key); the setup card offers the Persian speech model for Persian. */
const studioLanguage = (): string => {
  try {
    return localStorage.getItem('vse:lang') || 'en'
  } catch {
    return 'en'
  }
}

const mb = (v: number) => `${(v / 1024).toFixed(1)} GB`

const Machine: React.FC<{ data: AiOverview; onFree: () => void; busy: boolean }> = ({ data, onFree, busy }) => {
  const m = data.machine
  const usedV = m.vram_total_mb - m.vram_free_mb
  const usedR = m.ram_total_mb - m.ram_free_mb
  const llama = data.runtime.engines.llama
  const loaded = data.runtime.llama.loaded?.[0]
  return (
    <Card title={<><Cpu className="w-4 h-4 text-signal-400" /> This computer</>} right={
      <button onClick={onFree} disabled={busy} className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 disabled:opacity-50" title="Unload every AI model to free video memory">
        {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Power className="w-3 h-3" />} Free GPU memory
      </button>
    }>
      <div className="grid gap-4 md:grid-cols-3">
        <div className="min-w-0">
          <div className="text-[11px] text-ink-400 truncate" title={m.gpu_name}>{m.gpu_name || 'No NVIDIA GPU found'}</div>
          <div className="flex justify-between text-[11px] text-ink-300 mt-1"><span>Video memory</span><span className="font-mono">{mb(usedV)} / {mb(m.vram_total_mb)}</span></div>
          <Bar percent={m.vram_total_mb ? (usedV / m.vram_total_mb) * 100 : 0} tone={m.vram_free_mb < 2048 ? 'bg-amber-500' : 'bg-emerald-500'} />
          <div className="text-[10px] text-ink-500 mt-1">{mb(m.vram_free_mb)} free for AI</div>
        </div>
        <div className="min-w-0">
          <div className="text-[11px] text-ink-400">{m.cpu_threads} CPU threads</div>
          <div className="flex justify-between text-[11px] text-ink-300 mt-1"><span>Memory (RAM)</span><span className="font-mono">{mb(usedR)} / {mb(m.ram_total_mb)}</span></div>
          <Bar percent={m.ram_total_mb ? (usedR / m.ram_total_mb) * 100 : 0} tone="bg-ink-500" />
          <div className="text-[10px] text-ink-500 mt-1">{m.disk_free_gb} GB free on disk</div>
        </div>
        <div className="min-w-0 text-[11px] space-y-1">
          <div className="flex flex-wrap gap-1">
            <Badge tone={llama?.path ? (llama.gpu ? 'emerald' : 'amber') : 'rose'} title={llama?.path || 'llama.cpp not found'}>chat engine {llama?.path ? (llama.gpu ? '· GPU' : '· CPU only') : '· missing'}</Badge>
            <Badge tone={data.runtime.engines.acestep?.path ? 'emerald' : 'ink'}>music engine</Badge>
            <Badge tone={data.runtime.engines.sd?.path ? 'emerald' : 'ink'}>image engine</Badge>
          </div>
          <div className="flex flex-wrap gap-1">
            <Badge tone={data.improve.realesrgan ? 'emerald' : 'ink'}>AI upscaler</Badge>
            <Badge tone={data.improve.rife ? 'emerald' : 'ink'}>frame interpolation</Badge>
            <Badge tone={data.improve.vidstab ? 'emerald' : 'ink'}>stabilizer</Badge>
          </div>
          <div className="text-ink-500">{loaded ? `Loaded now: ${loaded}` : 'No chat model loaded right now'}</div>
          {loaded && data.runtime.llama.plan && <div className="text-ink-500" title={data.runtime.llama.plan.notes.join('\n')}>{data.runtime.llama.plan.headline}</div>}
        </div>
      </div>
    </Card>
  )
}

/** The models a provider lists at its /v1/models address, so a model name can be picked instead of typed. Empty while loading or when it lists none. */
function useProviderModels(providerId: string): string[] {
  // The list is kept with the provider it came from, so switching provider shows nothing until the new answer arrives.
  const [found, setFound] = useState<{ id: string; models: string[] }>({ id: '', models: [] })
  useEffect(() => {
    if (!providerId) return
    let live = true
    fetch(`/api/ai/providers/test?provider_id=${encodeURIComponent(providerId)}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })
      .then((r) => r.json())
      .then((d: { ok?: boolean; models?: unknown }) => {
        if (live && d?.ok && Array.isArray(d.models)) setFound({ id: providerId, models: d.models.filter((m): m is string => typeof m === 'string') })
      })
      .catch(() => undefined)
    return () => {
      live = false
    }
  }, [providerId])
  return found.id === providerId ? found.models : []
}

interface TaskRowProps {
  task: AiTask
  data: AiOverview
  owner: boolean
  onChanged: () => void
}

const TaskRow: React.FC<TaskRowProps> = ({ task, data, owner, onChanged }) => {
  const [route, setRoute] = useState<AiRoute>(task.route)
  const [saving, setSaving] = useState(false)
  const providers = data.providers.filter((p: AiProvider) => task.providers.includes(p.id) && p.enabled)
  const locals = data.models.filter((m) => task.candidates.includes(m.id))
  const providerModels = useProviderModels(route.source === 'provider' ? route.provider_id : '')

  const save = async (next: AiRoute) => {
    setRoute(next)
    setSaving(true)
    try {
      const res = await fetch(`/api/ai/routes/${task.id}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(next) })
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not save')
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not save')
      setRoute(task.route)
    } finally {
      setSaving(false)
    }
  }

  const source = route.source
  const cur = task.current
  return (
    <div className="grid gap-2 md:grid-cols-[minmax(0,1.1fr)_minmax(0,2fr)] py-3 border-t border-ink-800 first:border-t-0 first:pt-0">
      <div className="min-w-0">
        <div className="text-[13px] font-semibold text-white flex items-center gap-2">{task.label}{saving && <Loader2 className="w-3 h-3 animate-spin text-ink-400" />}</div>
        <div className="text-[11px] text-ink-500 leading-snug">{task.hint}</div>
        <div className={`text-[11px] mt-1.5 flex items-start gap-1.5 ${cur.ok ? 'text-emerald-300' : 'text-amber-300'}`}>
          {cur.ok ? <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 mt-1.5 shrink-0" /> : <AlertTriangle className="w-3 h-3 mt-0.5 shrink-0" />}
          <span className="min-w-0 break-words">{cur.ok ? <>Using <b>{cur.label}</b> <span className="text-ink-500">({cur.kind === 'local' ? 'on this computer' : 'provider'})</span></> : cur.message}</span>
        </div>
        {cur.warning && <div className="text-[10px] text-amber-300 mt-1">{cur.warning}</div>}
      </div>
      <div className="grid gap-2 sm:grid-cols-2 min-w-0">
        <label className="text-[10px] text-ink-500 min-w-0">Use
          <Select<AiRoute['source']> className={`${selectCls} mt-1`} disabled={!owner || saving} value={source} ariaLabel="Use"
            onChange={(v) => void save({
              ...route, source: v, model: '',
              provider_id: v === 'provider' ? (providers[0]?.id || '') : '',
              local_model: v === 'local' ? (locals.find((m) => m.installed)?.id || '') : '',
            })}
            options={[
              { value: 'auto', label: 'Auto: best local model, if installed' },
              { value: 'local', label: 'A specific local model', disabled: !locals.some((m) => m.installed), hint: locals.some((m) => m.installed) ? undefined : 'Install a compatible model first' },
              { value: 'provider', label: 'A provider', hint: providers.length === 0 ? 'Add one below first' : undefined, disabled: providers.length === 0 },
            ]} />
        </label>
        {source === 'local' && (
          <label className="text-[10px] text-ink-500 min-w-0">Local model
            <Select className={`${selectCls} mt-1`} disabled={!owner || saving} value={route.local_model} onChange={(v) => void save({ ...route, local_model: v })} ariaLabel="Local model"
              options={locals.map((m) => ({ value: m.id, label: m.name, hint: m.installed ? undefined : 'Not installed', disabled: !m.installed }))} />
          </label>
        )}
        {source === 'provider' && (
          <>
            <label className="text-[10px] text-ink-500 min-w-0">Provider
              <Select className={`${selectCls} mt-1`} disabled={!owner || saving} value={route.provider_id} onChange={(v) => void save({ ...route, provider_id: v, model: '' })} ariaLabel="Provider"
                options={providers.map((p) => ({ value: p.id, label: p.name }))} />
            </label>
            {task.id !== 'music' && providerModels.length > 0 && (
              <label className="text-[10px] text-ink-500 min-w-0 sm:col-span-2">Model on that provider
                <Select className={`${selectCls} mt-1 font-mono`} disabled={!owner || saving} value={route.model} onChange={(v) => void save({ ...route, model: v })} ariaLabel="Model on that provider" placeholder="Pick a model"
                  options={[...(route.model && !providerModels.includes(route.model) ? [route.model] : []), ...providerModels].map((m) => ({ value: m, label: m }))} />
              </label>
            )}
            {task.id !== 'music' && providerModels.length === 0 && (
              <label className="text-[10px] text-ink-500 min-w-0 sm:col-span-2">Model name on that provider
                <input key={route.provider_id} className={`${inputCls} mt-1 font-mono`} disabled={!owner || saving} defaultValue={route.model} placeholder="e.g. gpt-4o-mini, qwen3:8b, whisper-1" onBlur={(e) => e.target.value !== route.model && void save({ ...route, model: e.target.value.trim() })} spellCheck={false} />
              </label>
            )}
          </>
        )}
        {source !== 'provider' && providers.length > 0 && (
          <label className="text-[10px] text-ink-500 min-w-0 sm:col-span-2">If that fails, try
            <Select className={`${selectCls} mt-1`} disabled={!owner || saving} value={route.fallback} onChange={(v) => void save({ ...route, fallback: v })} ariaLabel="If that fails, try"
              options={[{ value: '', label: 'Nothing else (stay local)' }, ...providers.map((p) => ({ value: p.id, label: p.name }))]} />
          </label>
        )}
      </div>
    </div>
  )
}

/** The AI hub: what runs each AI feature, custom providers, local models, sharing models to other devices. */
export const ModelsPanel: React.FC = () => {
  const { data, error, refresh } = useAi()
  const [freeing, setFreeing] = useState(false)

  const freeGpu = async () => {
    setFreeing(true)
    try {
      await postJSON('/api/ai/runtime/stop', {})
      toast.success('AI models unloaded')
      await refresh()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not unload')
    } finally {
      setFreeing(false)
    }
  }

  if (!data) {
    return (
      <div className="flex-1 flex items-center justify-center text-ink-400 text-sm gap-2">
        {error ? <><AlertTriangle className="w-4 h-4 text-amber-400" /> {error}</> : <><Loader2 className="w-4 h-4 animate-spin" /> Loading AI models…</>}
      </div>
    )
  }

  const groups = Array.from(new Set(data.tasks.map((t) => t.group)))
  const setKeep = async (minutes: number) => {
    await fetch('/api/ai/prefs', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ keep_alive_min: minutes }) })
    await refresh()
  }

  return (
    <div className="panel-in flex-1 overflow-y-auto surface">
      <div className="max-w-5xl mx-auto p-4 md:p-6 space-y-4 pb-16">
        <header className="flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-signal-500 to-signal-700 ring-1 ring-inset ring-white/15 flex items-center justify-center shrink-0"><Brain className="w-5 h-5 text-white" /></div>
          <div className="min-w-0 flex-1">
            <h1 className="h-display">AI Models</h1>
            <p className="text-[12px] text-ink-400 leading-relaxed">
              Choose what powers each AI feature. Local models are preferred: private and free. Any feature can instead use a model on another
              computer, on your phone, or from a hosted service.
            </p>
          </div>
          <button onClick={() => void refresh()} className="p-2 rounded-lg text-ink-400 hover:text-white hover:bg-ink-800" aria-label="Refresh"><RefreshCw className="w-4 h-4" /></button>
        </header>

        {!data.is_owner && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">You are using the studio from another device, so these settings can only be changed on the computer that runs it.</div>
        )}

        <SetupCard language={studioLanguage()} owner={data.is_owner} onReady={refresh} />

        <Machine data={data} onFree={() => void freeGpu()} busy={freeing} />

        <Card title={<><Route className="w-4 h-4 text-amber-400" /> What each feature uses</>}>
          {groups.map((g) => (
            <div key={g} className="mb-4 last:mb-0">
              <div className="eyebrow mb-1">{g}</div>
              {data.tasks.filter((t) => t.group === g).map((t) => (
                <TaskRow key={`${t.id}-${JSON.stringify(t.route)}`} task={t} data={data} owner={data.is_owner} onChanged={() => void refresh()} />
              ))}
            </div>
          ))}
          <div className="border-t border-ink-800 pt-3 mt-1 flex flex-wrap items-center gap-2 text-[11px] text-ink-400">
            <Gauge className="w-3.5 h-3.5" /> Keep a model loaded after use for
            <Select className={`${selectCls} !w-auto`} disabled={!data.is_owner} value={data.prefs.keep_alive_min} onChange={(v) => void setKeep(v)} ariaLabel="Keep a model loaded after use for"
              options={[0, 2, 5, 15, 30, 60].map((v) => ({ value: v, label: v === 0 ? 'unload right away' : `${v} min` }))} />
            <span className="text-ink-500">longer = faster next time, but holds video memory</span>
          </div>
        </Card>

        <ProviderCard providers={data.providers} owner={data.is_owner} onChanged={() => void refresh()} />
        <DetectedCard />
        <DiscoverCard owner={data.is_owner} onChanged={() => void refresh()} />
        <HuggingFaceBrowser owner={data.is_owner} downloads={data.downloads} onChanged={() => void refresh()} />
        <LocalModels models={data.models} owner={data.is_owner} onChanged={() => void refresh()} />
        <GatewayCard prefs={data.prefs} owner={data.is_owner} onChanged={() => void refresh()} />
      </div>
    </div>
  )
}
