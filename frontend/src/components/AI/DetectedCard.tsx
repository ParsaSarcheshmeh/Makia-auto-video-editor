import React, { useCallback, useEffect, useState } from 'react'
import { AlertTriangle, Cpu, Loader2, RefreshCw, Server, Boxes } from 'lucide-react'
import { Badge, Card } from './aiUi'

/**
 * Model servers this machine can see.
 *
 * These are servers MakiaAutoVideo did not start: Ollama, LM Studio, vLLM,
 * SGLang, llama.cpp's server and ComfyUI. Each probe is short and cached, and a
 * port that does not answer is shown as offline with the last time it did,
 * never as an empty list. Nothing here asks the internet.
 */
type Provider = {
  id: string
  label: string
  kind: string
  status: string
  base_url?: string
  models?: string[]
  model_count?: number
  last_seen?: number | null
  detail?: string
}

type ProvidersPayload = {
  providers?: Provider[]
  cloud?: { id: string; label: string; source: string; configured: boolean }[]
}

type ModelLayerModel = {
  id: string
  aliases?: string[]
  installed: boolean
  capabilities?: Record<string, unknown>
  capability_text?: Record<string, string>
  fit?: { quantization?: string; fits?: boolean; arithmetic?: string; reason?: string }
}

type ModelsPayload = { models?: ModelLayerModel[]; qwen4?: ModelLayerModel }

const statusTone = (status: string) => {
  if (status === 'online') return 'emerald' as const
  if (status === 'configured') return 'sky' as const
  if (status === 'offline') return 'ink' as const
  return 'amber' as const
}

const age = (stamp?: number | null): string => {
  if (!stamp) return 'never seen'
  const seconds = Math.max(0, Math.floor(Date.now() / 1000 - stamp))
  if (seconds < 60) return `${seconds} s ago`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`
  return `${Math.floor(seconds / 86400)} d ago`
}

export const DetectedCard: React.FC = () => {
  const [providers, setProviders] = useState<Provider[] | null>(null)
  const [cloud, setCloud] = useState<ProvidersPayload['cloud']>([])
  const [qwen4, setQwen4] = useState<ModelLayerModel | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const load = useCallback(async (rescan = false) => {
    setBusy(true)
    setError(null)
    try {
      const response = await fetch(rescan ? '/api/ai/model-layer/providers/rescan' : '/api/ai/model-layer/providers', {
        method: rescan ? 'POST' : 'GET',
        headers: { Accept: 'application/json' },
      })
      if (!response.ok) throw new Error(`providers answered ${response.status}`)
      const body = (await response.json()) as ProvidersPayload
      setProviders(body.providers ?? [])
      setCloud(body.cloud ?? [])
      const models = await fetch('/api/ai/model-layer/models', { headers: { Accept: 'application/json' } })
      if (models.ok) {
        const payload = (await models.json()) as ModelsPayload
        setQwen4(payload.qwen4 ?? (payload.models ?? []).find((m) => m.id === 'qwen4-35b-a3b') ?? null)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'the probe layer did not answer')
    } finally {
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    void load(false)
  }, [load])

  const online = (providers ?? []).filter((p) => p.status === 'online')

  return (
    <Card
      title={<><Server className="w-4 h-4 text-signal-400" /> Other model servers</>}
      right={
        <button
          onClick={() => void load(true)}
          disabled={busy}
          className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 disabled:opacity-50"
          title="Probe every local port again"
        >
          {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />} Rescan
        </button>
      }
    >
      <p className="text-[11px] text-ink-400 mb-3">
        Servers already running on this machine. Probes stay on loopback, time out in under a second, and remember the last time a port answered.
      </p>

      {error && (
        <div className="flex items-center gap-2 text-[11px] text-amber-300 mb-3">
          <AlertTriangle className="w-3.5 h-3.5" /> {error}
        </div>
      )}

      {!providers && !error && (
        <div className="flex items-center gap-2 text-[11px] text-ink-400">
          <Loader2 className="w-3.5 h-3.5 animate-spin" /> Probing local ports…
        </div>
      )}

      {providers && online.length === 0 && (
        <div className="text-[11px] text-ink-400">
          No server answered. Start Ollama, LM Studio, vLLM, SGLang, llama-server or ComfyUI, then rescan.
        </div>
      )}

      {providers && providers.length > 0 && (
        <ul className="divide-y divide-ink-800">
          {providers.map((provider) => (
            <li key={provider.id} className="py-2 flex flex-wrap items-center gap-2 min-w-0">
              <span className="text-[12px] text-ink-100 min-w-0 truncate">{provider.label}</span>
              <Badge tone={statusTone(provider.status)}>{provider.status}</Badge>
              {provider.status === 'online' && (
                <span className="text-[11px] text-ink-400">
                  {provider.model_count ?? provider.models?.length ?? 0} model{(provider.model_count ?? provider.models?.length ?? 0) === 1 ? '' : 's'}
                </span>
              )}
              {provider.status === 'offline' && (
                <span className="text-[11px] text-ink-500">last seen {age(provider.last_seen)}</span>
              )}
              {provider.base_url && (
                <span className="ml-auto text-[10px] text-ink-500 font-mono truncate max-w-[45%]" title={provider.base_url}>{provider.base_url}</span>
              )}
            </li>
          ))}
        </ul>
      )}

      {cloud && cloud.length > 0 && (
        <div className="mt-3 text-[11px] text-ink-400">
          Hosted keys: {cloud.map((c) => `${c.label} ${c.configured ? 'configured' : 'missing'}`).join(', ')}. Values are never shown.
        </div>
      )}

      {qwen4 && (
        <div className="mt-4 border-t border-ink-800 pt-3">
          <div className="flex items-center gap-2 mb-1">
            <Boxes className="w-3.5 h-3.5 text-signal-400" />
            <span className="text-[12px] text-ink-100">Qwen4-35B-A3B</span>
            <Badge tone={qwen4.installed ? 'emerald' : 'ink'}>{qwen4.installed ? 'installed' : 'not installed'}</Badge>
          </div>
          <div className="text-[11px] text-ink-400 leading-relaxed">
            {qwen4.capability_text?.context_length ?? 'context unknown'} · {qwen4.capability_text?.modality ?? 'modality unknown'} · {qwen4.capability_text?.license ?? 'license unknown'}
          </div>
          {qwen4.fit && (
            <div className="mt-1 text-[11px] text-ink-400 leading-relaxed">
              <Cpu className="w-3 h-3 inline mr-1" />
              {qwen4.fit.fits ? 'Fits this machine' : 'Does not fit this machine'}
              {qwen4.fit.quantization ? ` at ${qwen4.fit.quantization}` : ''}
              {qwen4.fit.arithmetic ? `: ${qwen4.fit.arithmetic}` : ''}
            </div>
          )}
        </div>
      )}
    </Card>
  )
}
