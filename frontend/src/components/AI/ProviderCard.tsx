import React, { useState } from 'react'
import { CheckCircle2, KeyRound, Loader2, Lock, Pencil, Plus, Server, Trash2, XCircle, Zap } from 'lucide-react'
import type { AiProvider } from '../../lib/ai'
import { postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Badge, Card, Field, inputCls, selectCls } from './aiUi'
import { Select } from '../Select'

interface Preset {
  id: string
  label: string
  protocol: AiProvider['protocol']
  url: string
  hint: string
}

// Starting points. Only the address differs between them: the OpenAI-style
// protocol is the same for all of them.
const PRESETS: Preset[] = [
  { id: 'ollama', label: 'Ollama', protocol: 'openai', url: 'http://127.0.0.1:11434', hint: 'Ollama on this computer, or write the other computer\'s address.' },
  { id: 'lmstudio', label: 'LM Studio', protocol: 'openai', url: 'http://127.0.0.1:1234', hint: 'Turn on "Local Server" in LM Studio.' },
  { id: 'llamacpp', label: 'llama.cpp server', protocol: 'openai', url: 'http://127.0.0.1:8080', hint: 'A llama-server you started yourself.' },
  { id: 'phone', label: 'Model on my phone', protocol: 'openai', url: 'http://192.168.1.50:8080', hint: 'A server app on your phone (for example llama.cpp in Termux). Use the phone\'s Wi-Fi address; both devices must be on the same network.' },
  { id: 'openrouter', label: 'OpenRouter', protocol: 'openai', url: 'https://openrouter.ai/api/v1', hint: 'Hosted models; needs an API key.' },
  { id: 'groq', label: 'Groq', protocol: 'openai', url: 'https://api.groq.com/openai/v1', hint: 'Fast hosted models and Whisper; needs an API key.' },
  { id: 'openai', label: 'OpenAI', protocol: 'openai', url: 'https://api.openai.com/v1', hint: 'Needs an API key.' },
  { id: 'acestep', label: 'ACE-Step music server', protocol: 'acestep', url: 'http://127.0.0.1:8085', hint: 'An ace-server (acestep.cpp) running here or elsewhere.' },
  { id: 'a1111', label: 'Stable Diffusion WebUI', protocol: 'a1111', url: 'http://127.0.0.1:7860', hint: 'AUTOMATIC1111 or Forge started with --api.' },
]

const PROTOCOL_LABEL: Record<string, string> = { openai: 'OpenAI-style', acestep: 'ACE-Step', a1111: 'SD WebUI' }
const PROTOCOL_DOES: Record<string, string> = {
  openai: 'chat, vision, transcription, images',
  acestep: 'music',
  a1111: 'images',
}

interface FormState {
  name: string
  protocol: AiProvider['protocol']
  base_url: string
  api_key: string
  headers: string
  verify_tls: boolean
  timeout: number
  notes: string
}

const EMPTY: FormState = { name: '', protocol: 'openai', base_url: '', api_key: '', headers: '', verify_tls: true, timeout: 120, notes: '' }

const parseHeaders = (text: string): Record<string, string> => {
  const out: Record<string, string> = {}
  for (const line of text.split('\n')) {
    const i = line.indexOf(':')
    if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim()
  }
  return out
}

interface ProviderCardProps {
  providers: AiProvider[]
  owner: boolean
  onChanged: () => void
}

interface TestResult {
  ok: boolean
  message: string
  ms: number
  models: string[]
}

export const ProviderCard: React.FC<ProviderCardProps> = ({ providers, owner, onChanged }) => {
  const [editing, setEditing] = useState<string | 'new' | null>(null)
  const [form, setForm] = useState<FormState>(EMPTY)
  const [test, setTest] = useState<TestResult | null>(null)
  const [testing, setTesting] = useState(false)
  const [testingId, setTestingId] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [results, setResults] = useState<Record<string, TestResult>>({})
  const [hint, setHint] = useState('')

  const startNew = (preset?: Preset) => {
    setEditing('new')
    setTest(null)
    setHint(preset?.hint || '')
    setForm({ ...EMPTY, name: preset?.label || '', protocol: preset?.protocol || 'openai', base_url: preset?.url || '' })
  }

  const startEdit = (p: AiProvider) => {
    setEditing(p.id)
    setTest(null)
    setHint('')
    setForm({ name: p.name, protocol: p.protocol, base_url: p.base_url, api_key: '', headers: '', verify_tls: p.verify_tls, timeout: p.timeout, notes: p.notes })
  }

  // Only fields the user touched are sent, so a saved key or header list is kept.
  const payload = (): Record<string, unknown> => {
    const body: Record<string, unknown> = {
      name: form.name, protocol: form.protocol, base_url: form.base_url, verify_tls: form.verify_tls, timeout: form.timeout, notes: form.notes,
    }
    if (form.api_key) body.api_key = form.api_key
    if (form.headers.trim()) body.headers = parseHeaders(form.headers)
    return body
  }

  const runTest = async (provider_id = '', body: Record<string, unknown> = payload()): Promise<TestResult> => {
    return postJSON<TestResult>(`/api/ai/providers/test${provider_id ? `?provider_id=${provider_id}` : ''}`, body)
  }

  const testForm = async () => {
    setTesting(true)
    try {
      setTest(await runTest(editing && editing !== 'new' ? editing : ''))
    } catch (e) {
      setTest({ ok: false, message: e instanceof Error ? e.message : 'Test failed', ms: 0, models: [] })
    } finally {
      setTesting(false)
    }
  }

  const save = async () => {
    setSaving(true)
    try {
      if (editing === 'new') await postJSON('/api/ai/providers', payload())
      else {
        const res = await fetch(`/api/ai/providers/${editing}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload()) })
        if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not save')
      }
      toast.success('Provider saved')
      setEditing(null)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not save')
    } finally {
      setSaving(false)
    }
  }

  const remove = async (p: AiProvider) => {
    if (!window.confirm(`Remove "${p.name}"? Tasks using it go back to Auto.`)) return
    await fetch(`/api/ai/providers/${p.id}`, { method: 'DELETE' })
    onChanged()
  }

  const quickTest = async (p: AiProvider) => {
    setTestingId(p.id)
    try {
      const res = await runTest(p.id, {})
      setResults((r) => ({ ...r, [p.id]: res }))
    } catch (e) {
      setResults((r) => ({ ...r, [p.id]: { ok: false, message: e instanceof Error ? e.message : 'Failed', ms: 0, models: [] } }))
    } finally {
      setTestingId(null)
    }
  }

  const isHttps = form.base_url.trim().toLowerCase().startsWith('https')

  return (
    <Card
      title={<><Server className="w-4 h-4 text-sky-400" /> Providers <span className="text-[11px] font-normal text-ink-500">({providers.length})</span></>}
      right={owner && !editing && (
        <button onClick={() => startNew()} className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold">
          <Plus className="w-3.5 h-3.5" /> Add provider
        </button>
      )}
    >
      <p className="text-[11px] text-ink-400 leading-relaxed mb-3">
        A provider is any server that has an AI model: another computer at home, a model on your phone, or a hosted service. Add as many as you
        like (http or https), then choose which one each task uses in the table above.
      </p>

      {providers.length === 0 && !editing && (
        <div className="rounded-xl border border-dashed border-ink-700 p-4 text-center text-[11px] text-ink-500">
          No providers yet. Local models work without any.
          {owner && (
            <div className="flex flex-wrap justify-center gap-1.5 mt-3">
              {PRESETS.slice(0, 5).map((p) => (
                <button key={p.id} onClick={() => startNew(p)} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-ink-200 text-[11px]">{p.label}</button>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="grid gap-2 md:grid-cols-2">
        {providers.map((p) => {
          const r = results[p.id]
          return (
            <div key={p.id} className="rounded-xl border border-ink-800 bg-ink-950 p-3 min-w-0">
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-semibold text-sm text-white truncate flex-1">{p.name}</span>
                <Badge tone="sky" title={PROTOCOL_DOES[p.protocol]}>{PROTOCOL_LABEL[p.protocol]}</Badge>
              </div>
              <div className="text-[11px] text-ink-400 font-mono mt-1 truncate flex items-center gap-1" title={p.base_url}>
                {p.base_url.startsWith('https') && <Lock className="w-3 h-3 text-emerald-400 shrink-0" />}
                <span className="truncate">{p.base_url}</span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 mt-2">
                {p.has_key && <Badge tone="ink"><KeyRound className="w-3 h-3 mr-1" />{p.key_hint}</Badge>}
                {!p.verify_tls && <Badge tone="amber" title="Certificate is not checked">self-signed OK</Badge>}
                <span className="text-[10px] text-ink-500">for {PROTOCOL_DOES[p.protocol]}</span>
              </div>
              {r && r.message && (
                <div className={`mt-2 flex gap-1.5 text-[11px] ${r.ok ? 'text-emerald-300' : 'text-rose-300'}`}>
                  {r.ok ? <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5" /> : <XCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />}
                  <span className="min-w-0 break-words">{r.message}{r.ok ? ` (${r.ms} ms)` : ''}</span>
                </div>
              )}
              {owner && (
                <div className="flex gap-1.5 mt-2.5">
                  <button onClick={() => void quickTest(p)} disabled={testingId === p.id} className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 disabled:opacity-60">{testingId === p.id ? <Loader2 className="w-3 h-3 animate-spin" /> : <Zap className="w-3 h-3" />} Test</button>
                  <button onClick={() => startEdit(p)} className="flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200"><Pencil className="w-3 h-3" /> Edit</button>
                  <button onClick={() => void remove(p)} className="ml-auto flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-rose-300 hover:bg-rose-500/10" aria-label={`Remove ${p.name}`}><Trash2 className="w-3 h-3" /></button>
                </div>
              )}
            </div>
          )
        })}
      </div>

      {editing && owner && (
        <div className="mt-3 rounded-xl border border-signal-500/40 bg-signal-500/5 p-3">
          <h4 className="text-xs font-bold text-white mb-2">{editing === 'new' ? 'New provider' : 'Edit provider'}</h4>
          {editing === 'new' && (
            <div className="flex flex-wrap gap-1.5 mb-3">
              {PRESETS.map((p) => (
                <button key={p.id} onClick={() => startNew(p)} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-ink-200 text-[10px]">{p.label}</button>
              ))}
            </div>
          )}
          {hint && <p className="text-[11px] text-sky-300 mb-2">{hint}</p>}
          <div className="grid gap-2.5 md:grid-cols-2">
            <Field label="Name"><input className={inputCls} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="Living-room PC" maxLength={60} /></Field>
            <Field label="Kind">
              <Select<FormState['protocol']> className={selectCls} value={form.protocol} onChange={(v) => setForm({ ...form, protocol: v })} ariaLabel="Kind"
                options={[
                  { value: 'openai', label: 'OpenAI-style: chat, vision, transcription, images' },
                  { value: 'acestep', label: 'ACE-Step: music' },
                  { value: 'a1111', label: 'Stable Diffusion WebUI: images' },
                ]} />
            </Field>
            <div className="md:col-span-2">
              <Field label="Address" hint="http:// or https://. For a phone or another computer use its Wi-Fi address, e.g. http://192.168.1.50:8080">
                <input className={`${inputCls} font-mono`} value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })} placeholder="http://192.168.1.50:8080" spellCheck={false} />
              </Field>
            </div>
            <Field label={`API key${editing !== 'new' ? ' (leave empty to keep the saved one)' : ' (if the server needs one)'}`}>
              <input className={inputCls} type="password" autoComplete="off" value={form.api_key} onChange={(e) => setForm({ ...form, api_key: e.target.value })} placeholder="sk-…" />
            </Field>
            <Field label="Timeout (seconds)">
              <input className={inputCls} type="number" min={5} max={1800} value={form.timeout} onChange={(e) => setForm({ ...form, timeout: Number(e.target.value) || 120 })} />
            </Field>
            {isHttps && (
              <label className="md:col-span-2 flex items-start gap-2 text-[11px] text-ink-300 cursor-pointer">
                <input type="checkbox" checked={form.verify_tls} onChange={(e) => setForm({ ...form, verify_tls: e.target.checked })} className="mt-0.5 accent-signal-500" />
                <span>
                  Check the server's certificate
                  <span className="block text-[10px] text-ink-500">Turn this off only for a server on your own network that uses a self-signed certificate.</span>
                </span>
              </label>
            )}
            <div className="md:col-span-2">
              <Field label={`Extra headers (one per line, "Name: value")${editing !== 'new' ? ' — leave empty to keep the saved ones' : ''}`}>
                <textarea className={`${inputCls} font-mono h-14`} value={form.headers} onChange={(e) => setForm({ ...form, headers: e.target.value })} placeholder="X-Api-Version: 2" spellCheck={false} />
              </Field>
            </div>
          </div>
          {test && (
            <div className={`mt-3 rounded-lg border p-2 text-[11px] ${test.ok ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200' : 'border-rose-500/40 bg-rose-500/10 text-rose-200'}`} role="status">
              <div className="flex gap-1.5">
                {test.ok ? <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> : <XCircle className="w-3.5 h-3.5 shrink-0" />}
                <span className="min-w-0 break-words">{test.message}{test.ok ? ` (${test.ms} ms)` : ''}</span>
              </div>
              {test.ok && test.models.length > 0 && (
                <div className="flex flex-wrap gap-1 mt-2">
                  {test.models.slice(0, 24).map((m) => <Badge key={m} tone="ink">{m}</Badge>)}
                  {test.models.length > 24 && <span className="text-ink-500">+{test.models.length - 24} more</span>}
                </div>
              )}
            </div>
          )}
          <div className="flex flex-wrap gap-2 mt-3">
            <button onClick={() => void testForm()} disabled={testing || !form.base_url} className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-xs text-ink-100 disabled:opacity-50">
              {testing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Zap className="w-3.5 h-3.5" />} Test connection
            </button>
            <button onClick={() => void save()} disabled={saving || !form.name || !form.base_url} className="px-3 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-xs font-semibold disabled:opacity-50">
              {saving ? 'Saving…' : 'Save provider'}
            </button>
            <button onClick={() => setEditing(null)} className="px-3 py-1.5 rounded-lg text-xs text-ink-400 hover:text-white">Cancel</button>
          </div>
        </div>
      )}
    </Card>
  )
}
