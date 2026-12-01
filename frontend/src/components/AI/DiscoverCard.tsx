import React, { useCallback, useEffect, useState } from 'react'
import { FolderPlus, Loader2, Plug, Radar, RefreshCw, X } from 'lucide-react'
import type { DiscoverResult, DiscoveredServer } from '../../lib/ai'
import { getJSON, postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Badge, Card, inputCls } from './aiUi'
import { PlacementView, UseFor } from './ModelBits'

const size = (gbs: number) => (gbs >= 1 ? `${gbs.toFixed(1)} GB` : `${Math.round(gbs * 1000)} MB`)

interface Props {
  owner: boolean
  /** Called after something changed that the rest of the AI tab shows (a provider was saved, a folder added). */
  onChanged: () => void
}

/**
 * Models that other programs already have on this computer, found without being told where.
 *
 * Files: GGUF models from LM Studio, Ollama, llama.cpp, Jan, GPT4All, the Hugging Face cache and folders the person added.
 * The studio runs them where they are (nothing is copied) with the same memory planning as its own models, so a big
 * mixture-of-experts model is placed between video memory and RAM. Servers: programs that already answer on their usual
 * port; one click saves one as a provider.
 */
export const DiscoverCard: React.FC<Props> = ({ owner, onChanged }) => {
  const [found, setFound] = useState<DiscoverResult | null>(null)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')
  const [folder, setFolder] = useState('')

  const load = useCallback(async (scan: boolean) => {
    try {
      setFound(scan ? await postJSON<DiscoverResult>('/api/ai/discover/scan', {}) : await getJSON<DiscoverResult>('/api/ai/discover'))
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not search')
    } finally {
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    void load(false)
  }, [load])

  /** Searches again on request: the spinner shows until the answer arrives. */
  const search = async () => {
    setBusy(true)
    await load(true)
  }

  const saveFolders = async (folders: string[]) => {
    const res = await fetch('/api/ai/prefs', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model_folders: folders }) })
    if (!res.ok) {
      toast.error('Could not save the folders')
      return
    }
    await search()
    onChanged()
  }

  const addFolder = async () => {
    const dir = folder.trim()
    if (!dir || !found) return
    if (found.folders.includes(dir)) {
      setFolder('')
      return
    }
    await saveFolders([...found.folders, dir])
    setFolder('')
  }

  const saveServer = async (s: DiscoveredServer) => {
    try {
      await postJSON('/api/ai/discover/server', { base_url: s.base_url, name: '' })
      toast.success(`${s.app} is saved as a provider. Choose it for any feature above.`)
      await load(false)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not save the provider')
    }
  }

  const models = found?.models ?? []
  const servers = found?.servers ?? []
  return (
    <Card
      title={<><Radar className="w-4 h-4 text-ink-400" /> Found on this computer</>}
      right={
        <button onClick={() => void search()} disabled={busy || !owner} className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 disabled:opacity-50" title="Look through the usual places again">
          {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />} Search again
        </button>
      }
    >
      <p className="text-[11px] text-ink-400 leading-relaxed mb-3">
        The studio looks for models that LM Studio, Ollama, llama.cpp, Jan, GPT4All and the Hugging Face cache already keep here, and for programs that
        already serve models on this computer. Nothing is copied: a model runs from where it is, and any of them can answer any feature that fits what it
        can do. Big mixture-of-experts models are split between video memory and RAM for you.
      </p>
      {error && <p className="text-[11px] text-rose-300 mb-2">{error}</p>}
      {!found && !error && <div className="flex items-center gap-2 text-[11px] text-ink-400"><Loader2 className="w-3.5 h-3.5 animate-spin" /> Looking…</div>}

      {found && (
        <div className="space-y-4">
          <div>
            <h4 className="eyebrow mb-2">Model files</h4>
            {models.length === 0 && <p className="text-[11px] text-ink-500">No model files from other programs were found. Add the folder you keep them in below.</p>}
            <div className="grid gap-2 md:grid-cols-2">
              {models.map((m) => (
                <div key={m.id} className="rounded-xl border border-ink-500/25 bg-ink-500/5 p-3 min-w-0">
                  <div className="font-semibold text-[13px] text-white break-words">{m.name}</div>
                  <div className="flex flex-wrap items-center gap-1 mt-1">
                    <Badge tone="sky">{m.external_app}</Badge>
                    <Badge tone="ink">{size(m.size_gb)}</Badge>
                    {m.moe && <Badge tone="violet" title="Many experts, only a few work on each word">MoE{m.active_b ? ` · ${m.active_b}B active` : ''}</Badge>}
                    {m.abilities?.vision && <Badge tone="signal" title="Has a vision projector: it can look at pictures">Sees pictures</Badge>}
                    {m.abilities?.audio && <Badge tone="signal">Hears sound</Badge>}
                  </div>
                  {m.placement && <PlacementView placement={m.placement} />}
                  <UseFor model={m} owner={owner} />
                  <p className="text-[10px] text-ink-500 leading-snug mt-2 break-all">{m.note}</p>
                </div>
              ))}
            </div>
          </div>

          <div>
            <h4 className="eyebrow mb-2">Programs serving models right now</h4>
            {servers.length === 0 && <p className="text-[11px] text-ink-500">None answered on their usual ports (Ollama 11434, LM Studio 1234, llama.cpp 8080, KoboldCpp 5001, Jan 1337).</p>}
            <div className="space-y-1.5">
              {servers.map((s) => (
                <div key={s.base_url} className="flex items-center gap-2 rounded-lg border border-ink-800 bg-ink-950 px-3 py-2 min-w-0">
                  <Plug className="w-3.5 h-3.5 text-ink-400 shrink-0" />
                  <div className="min-w-0 flex-1">
                    <div className="text-[12px] text-white font-semibold truncate">{s.app} <span className="font-mono text-[10px] text-ink-500">{s.base_url}</span></div>
                    <div className="text-[10px] text-ink-400 truncate" title={s.models.join(', ')}>{s.models.length ? `${s.models.length} model${s.models.length === 1 ? '' : 's'}: ${s.models.slice(0, 4).join(', ')}${s.models.length > 4 ? '…' : ''}` : 'No models loaded yet'}</div>
                  </div>
                  {s.added ? (
                    <Badge tone="emerald">Saved as a provider</Badge>
                  ) : (
                    <button onClick={() => void saveServer(s)} disabled={!owner} className="px-2.5 py-1 rounded-md bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:opacity-40 shrink-0">Use as a provider</button>
                  )}
                </div>
              ))}
            </div>
          </div>

          <div>
            <h4 className="eyebrow mb-2">Folders searched as well</h4>
            <div className="flex flex-wrap gap-1.5 mb-2">
              {found.folders.map((f) => (
                <span key={f} className="inline-flex items-center gap-1 rounded-md bg-ink-800 px-2 py-1 text-[11px] text-ink-200 font-mono max-w-full">
                  <span className="truncate">{f}</span>
                  {owner && <button onClick={() => void saveFolders(found.folders.filter((x) => x !== f))} className="text-ink-400 hover:text-rose-300 shrink-0" aria-label={`Stop searching ${f}`}><X className="w-3 h-3" /></button>}
                </span>
              ))}
              {found.folders.length === 0 && <span className="text-[11px] text-ink-500">Only the usual places (LM Studio, Ollama, the Hugging Face cache, ~/models, Downloads ...).</span>}
            </div>
            {owner && (
              <div className="flex gap-2">
                <input className={`${inputCls} font-mono`} value={folder} onChange={(e) => setFolder(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && void addFolder()} placeholder="/path/to/your/models" spellCheck={false} aria-label="Folder to search for models" />
                <button onClick={() => void addFolder()} disabled={!folder.trim() || busy} className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 disabled:opacity-40 shrink-0"><FolderPlus className="w-3.5 h-3.5" /> Add</button>
              </div>
            )}
          </div>
        </div>
      )}
    </Card>
  )
}
