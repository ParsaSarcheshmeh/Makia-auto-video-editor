import React, { useState } from 'react'
import { Brain, Loader2 } from 'lucide-react'
import { routeToModel } from '../../lib/ai'
import { useAi } from '../../lib/aiContext'
import { toast } from '../../lib/toast'
import { selectCls } from '../AI/aiUi'
import { PlacementView } from '../AI/ModelBits'
import { Select } from '../Select'

const AUTOMATIC = ''

/**
 * Which model Auto Edit thinks with, chosen where Auto Edit starts. Every installed model that can look at pictures is on the
 * list, whichever program it came from (the AI Models tab, a Hugging Face install, LM Studio, Ollama ...): Auto Edit judges every
 * picture it makes, so a model that cannot see is not offered. A bigger model is slower on a small card; the line under the menu
 * says where its weights will go on this computer.
 */
export const BrainPicker: React.FC<{ onChanged: () => void }> = ({ onChanged }) => {
  const { data, refresh } = useAi()
  const [busy, setBusy] = useState(false)
  const task = data?.tasks.find((t) => t.id === 'autoedit')
  if (!data || !task) return null

  const models = data.models.filter((m) => m.installed && m.tasks.includes('autoedit'))
  const route = task.route
  const byProvider = route.source === 'provider'
  const chosen = route.source === 'local' ? route.local_model : AUTOMATIC
  const shown = models.find((m) => m.id === chosen)

  const choose = async (id: string) => {
    if (!data.is_owner) return
    setBusy(true)
    try {
      if (id === AUTOMATIC) {
        const res = await fetch('/api/ai/routes/autoedit', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...route, source: 'auto', local_model: '', provider_id: '', model: '' }),
        })
        if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not save')
      } else {
        await routeToModel(task, id)
      }
      await refresh()
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not save')
    } finally {
      setBusy(false)
    }
  }

  if (byProvider) {
    return <p className="mt-2 text-[11px] text-ink-400"><Brain className="inline w-3 h-3 mr-1 text-signal-400" />Thinks with a provider ({task.current.ok ? task.current.label : 'not ready'}). Change it in the AI Models tab.</p>
  }
  return (
    <div className="mt-3">
      <div className="text-[11px] text-ink-400 mb-1 flex items-center gap-1.5">
        <Brain className="w-3 h-3 text-signal-400" /> Thinks with {busy && <Loader2 className="w-3 h-3 animate-spin" />}
      </div>
      <Select
        className={selectCls}
        disabled={!data.is_owner || busy}
        value={chosen}
        ariaLabel="Model Auto Edit thinks with"
        onChange={(v) => void choose(v)}
        options={[
          { value: AUTOMATIC, label: 'Automatic: the best installed model', hint: task.current.ok && route.source === 'auto' ? task.current.label : undefined },
          ...models.map((m) => ({ value: m.id, label: m.name, hint: m.placement ? m.placement.headline : undefined })),
        ]}
      />
      {shown?.placement && <PlacementView placement={shown.placement} />}
    </div>
  )
}
