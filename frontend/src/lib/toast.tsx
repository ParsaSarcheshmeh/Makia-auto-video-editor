import React, { useEffect, useState } from 'react'
import { CheckCircle2, AlertTriangle, Info, X, Loader2 } from 'lucide-react'

export type ToastKind = 'success' | 'error' | 'info' | 'loading'

export interface Toast {
  id: number
  kind: ToastKind
  message: string
  /** ms before auto-dismiss; 0 keeps it until dismissed (used for loading). */
  duration: number
}

type Listener = (toasts: Toast[]) => void

// Module-level store so any component (or plain function) can raise a toast
// without threading a context through the whole tree.
let _toasts: Toast[] = []
let _seq = 1
const _listeners = new Set<Listener>()

function emit() {
  for (const l of _listeners) l(_toasts)
}

function push(kind: ToastKind, message: string, duration: number): number {
  const id = _seq++
  _toasts = [..._toasts, { id, kind, message, duration }]
  emit()
  if (duration > 0) {
    window.setTimeout(() => dismiss(id), duration)
  }
  return id
}

export function dismiss(id: number) {
  _toasts = _toasts.filter((t) => t.id !== id)
  emit()
}

/** Update an existing toast in place (e.g. turn a loading toast into success). */
export function update(id: number, kind: ToastKind, message: string, duration = 4000) {
  _toasts = _toasts.map((t) => (t.id === id ? { ...t, kind, message, duration } : t))
  emit()
  if (duration > 0) window.setTimeout(() => dismiss(id), duration)
}

export const toast = {
  success: (m: string, d = 3500) => push('success', m, d),
  error: (m: string, d = 6000) => push('error', m, d),
  info: (m: string, d = 4000) => push('info', m, d),
  /** Returns the id; keep it open until you call update()/dismiss(). */
  loading: (m: string) => push('loading', m, 0),
  dismiss,
  update,
}

// A toast is the one light surface in the studio, the way the site inverts a small message: dark ink on light paper.
const ICONS: Record<ToastKind, React.ReactNode> = {
  success: <CheckCircle2 className="w-4 h-4 text-ink-950/80" />,
  error: <AlertTriangle className="w-4 h-4 text-ink-950/80" />,
  info: <Info className="w-4 h-4 text-ink-950/80" />,
  loading: <Loader2 className="w-4 h-4 text-ink-950/80 animate-spin" />,
}

const FILL: Record<ToastKind, string> = {
  success: 'bg-emerald-400 text-ink-950',
  error: 'bg-rose-400 text-ink-950',
  info: 'bg-ink-50 text-ink-950',
  loading: 'bg-ink-50 text-ink-950',
}

export const ToastHost: React.FC = () => {
  const [toasts, setToasts] = useState<Toast[]>(_toasts)
  useEffect(() => {
    _listeners.add(setToasts)
    return () => {
      _listeners.delete(setToasts)
    }
  }, [])

  return (
    <div className="fixed bottom-[4.75rem] md:bottom-4 left-3 right-3 md:left-auto md:right-4 z-[100] flex flex-col gap-2 md:max-w-sm pointer-events-none">
      {toasts.map((t) => (
        <div
          key={t.id}
          role="status"
          className={`pointer-events-auto flex items-start gap-2.5 ${FILL[t.kind]} rounded-lg px-3.5 py-2.5 shadow-[0_20px_44px_-16px_rgba(0,0,0,0.8)] animate-toast-in`}
        >
          <div className="mt-0.5 shrink-0">{ICONS[t.kind]}</div>
          <div className="text-xs leading-relaxed flex-1 break-words">{t.message}</div>
          <button
            onClick={() => dismiss(t.id)}
            className="text-ink-950/50 hover:text-ink-950 transition shrink-0"
            aria-label="Dismiss notification"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
    </div>
  )
}
