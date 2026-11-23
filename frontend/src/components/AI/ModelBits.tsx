import React, { useState } from 'react'
import { Loader2 } from 'lucide-react'
import { MODEL_TASKS, routeToModel } from '../../lib/ai'
import type { AiModel, AiPlacement } from '../../lib/ai'
import { useAi } from '../../lib/aiContext'
import { toast } from '../../lib/toast'

const gb = (mb: number) => `${(mb / 1024).toFixed(1)} GB`

/**
 * Where a model's weights go on this computer, as a bar: video memory (green), RAM (blue) and the part the system reads
 * from the disk while the model runs (amber), with the server's one-sentence summary underneath. For a mixture-of-experts
 * model the bar shows what the placement is for: the parts used for every word on the card, the many experts in RAM.
 */
export const PlacementView: React.FC<{ placement: AiPlacement }> = ({ placement: p }) => {
  const inRam = Math.max(0, p.ram_mb - p.stream_mb)
  const total = p.gpu_mb + p.ram_mb || 1
  const seg = (mb: number, cls: string, label: string) =>
    mb > 1 ? <div className={cls} style={{ width: `${(mb / total) * 100}%` }} title={`${label}: ${gb(mb)}`} /> : null
  return (
    <div className="mt-2" title={p.notes.join('\n')}>
      <div className="flex h-1.5 rounded-full overflow-hidden bg-ink-800" role="img" aria-label={p.headline}>
        {seg(p.gpu_mb, 'bg-emerald-500', 'Video memory')}
        {seg(inRam, 'bg-sky-500', 'RAM')}
        {seg(p.stream_mb, 'bg-amber-500', 'Read from disk')}
      </div>
      <div className="mt-1 text-[10px] text-ink-400 leading-snug">
        {p.headline}
        {p.estimated ? ' · estimate from the size' : ''}
        {p.moe && p.mode !== 'gpu' ? ` · ${p.experts_used} of ${p.experts} experts work on each word` : ''}
      </div>
      {(p.mode === 'stream' || p.mode === 'no') && p.notes[0] && <div className="mt-0.5 text-[10px] text-amber-300 leading-snug">{p.notes[0]}</div>}
    </div>
  )
}

/**
 * "Use for ..." chips: one click sends a task (Auto Edit, translation, ...) to this model. A chip is lit when the task's
 * route already points here; a model can serve every text task, and the ones that look at pictures only when it has a
 * vision projector (the server decides which chips exist, through the model's task list).
 */
export const UseFor: React.FC<{ model: AiModel; owner: boolean }> = ({ model, owner }) => {
  const { data, refresh } = useAi()
  const [busy, setBusy] = useState('')
  if (!data || !model.installed) return null
  const chips = MODEL_TASKS.filter((t) => model.tasks.includes(t.id))
  if (!chips.length) return null

  const choose = async (taskId: string) => {
    const task = data.tasks.find((t) => t.id === taskId)
    if (!task || !owner) return
    setBusy(taskId)
    try {
      await routeToModel(task, model.id)
      await refresh()
      toast.success(`${model.name} now answers ${task.label}`)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not save')
    } finally {
      setBusy('')
    }
  }

  return (
    <div className="mt-2.5">
      <div className="text-[10px] text-ink-500 mb-1">Use for</div>
      <div className="flex flex-wrap gap-1">
        {chips.map((t) => {
          const task = data.tasks.find((x) => x.id === t.id)
          const on = task?.route.source === 'local' && task.route.local_model === model.id
          return (
            <button
              key={t.id}
              onClick={() => void choose(t.id)}
              disabled={!owner || !!busy || on}
              aria-pressed={on}
              title={on ? `${t.label} already uses this model` : `Let this model answer: ${t.label}`}
              className={`flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-semibold disabled:cursor-default ${on ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700 disabled:opacity-50'}`}
            >
              {busy === t.id && <Loader2 className="w-2.5 h-2.5 animate-spin" />}
              {t.label}
            </button>
          )
        })}
      </div>
    </div>
  )
}
