/**
 * "now", "2 min ago", "yesterday": a moment (seconds since 1970) as a person would say it. Short on purpose — it is read
 * at a glance, next to a phone's name or a file's size.
 */
export function ago(at: number, now = Date.now() / 1000): string {
  const secs = Math.max(0, Math.round(now - at))
  if (secs < 45) return 'now'
  if (secs < 3600) return `${Math.round(secs / 60)} min ago`
  if (secs < 86400) return `${Math.round(secs / 3600)} h ago`
  const days = Math.round(secs / 86400)
  return days === 1 ? 'yesterday' : `${days} days ago`
}
