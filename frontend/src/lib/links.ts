/**
 * Link formatting helpers: turn (text, url) pairs into clickable text for chat
 * apps, and copy it to the clipboard in a way that also works on plain-http
 * home-network addresses (where the modern Clipboard API is unavailable).
 */

export interface LinkRow {
  text: string
  url: string
}

const esc = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

/** Only links a chat app will open: http(s), tg:// and t.me. */
export function validUrl(raw: string): string | null {
  const text = raw.trim()
  if (!text) return null
  let candidate = text
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(text) && !/^tg:/i.test(text)) {
    // No scheme typed. Home-network addresses (IPs, *.local, localhost) are
    // plain http — the studio has no certificate — everything else https.
    const host = text.split(/[/:?#]/)[0].toLowerCase()
    const local = /^\d{1,3}(\.\d{1,3}){3}$/.test(host) || host.endsWith('.local') || host === 'localhost'
    candidate = `${local ? 'http' : 'https'}://${text}`
  }
  try {
    const u = new URL(candidate)
    if (!['http:', 'https:', 'tg:'].includes(u.protocol)) return null
    if (u.protocol !== 'tg:' && !u.hostname) return null
    return u.toString()
  } catch {
    return null
  }
}

export type Format = 'rich' | 'markdown' | 'html' | 'plain' | 'bbcode'

export function formatLinks(rows: { text: string; url: string }[], fmt: Format): string {
  const lines = rows.map(({ text, url }) => {
    const label = text.trim() || url
    switch (fmt) {
      case 'markdown':
        return `[${label.replace(/([[\]])/g, '\\$1')}](${url.replace(/\)/g, '%29')})`
      case 'html':
      case 'rich':
        return `<a href="${esc(url)}">${esc(label)}</a>`
      case 'bbcode':
        return `[url=${url}]${label}[/url]`
      default:
        return label === url ? url : `${label}: ${url}`
    }
  })
  return fmt === 'rich' ? lines.join('<br>') : lines.join('\n')
}

/**
 * Copy HTML so apps paste it as clickable text. The async Clipboard API needs
 * a secure context (https or localhost); on a plain-http Wi-Fi address the
 * browser hides it, so we fall back to selecting a hidden rich-text node and
 * using the legacy copy command — that path copies HTML as well.
 */
export async function copyRich(html: string, plain: string): Promise<boolean> {
  try {
    if (window.isSecureContext && navigator.clipboard && 'ClipboardItem' in window) {
      await navigator.clipboard.write([
        new ClipboardItem({
          'text/html': new Blob([html], { type: 'text/html' }),
          'text/plain': new Blob([plain], { type: 'text/plain' }),
        }),
      ])
      return true
    }
  } catch {
    /* fall through to the legacy path */
  }
  const holder = document.createElement('div')
  holder.contentEditable = 'true'
  holder.innerHTML = html
  holder.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0;user-select:text'
  document.body.appendChild(holder)
  const range = document.createRange()
  range.selectNodeContents(holder)
  const sel = window.getSelection()
  sel?.removeAllRanges()
  sel?.addRange(range)
  let ok = false
  try {
    ok = document.execCommand('copy')
  } catch {
    ok = false
  }
  sel?.removeAllRanges()
  holder.remove()
  return ok
}

export async function copyPlain(text: string): Promise<boolean> {
  try {
    if (window.isSecureContext && navigator.clipboard) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    /* legacy below */
  }
  const area = document.createElement('textarea')
  area.value = text
  area.style.cssText = 'position:fixed;left:-9999px;top:0'
  document.body.appendChild(area)
  area.select()
  let ok = false
  try {
    ok = document.execCommand('copy')
  } catch {
    ok = false
  }
  area.remove()
  return ok
}

