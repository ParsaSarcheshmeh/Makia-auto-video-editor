/**
 * Sticker artwork is drawn in the browser on a <canvas> and uploaded as a
 * transparent PNG, so a sticker is just a picture layer to the export engine
 * (no emoji font needed on the server). Each maker returns a PNG Blob.
 */

export const EMOJI_STICKERS = [
  '😂', '😍', '🥰', '😎', '🤩', '😮', '😢', '😡', '🤔', '🙏', '👏', '👍',
  '👀', '🔥', '💯', '✨', '⭐', '🎉', '🎂', '🎁', '❤️', '💔', '💖', '💐',
  '🌹', '🌸', '☀️', '🌙', '⚡', '💰', '🏆', '🚀', '📌', '✅', '❌', '⚠️',
  '🎵', '🎬', '📸', '☕', '🍕', '⚽', '🐱', '🐶', '👑', '💡', '👉', '👇',
]

export interface BadgeStyle {
  id: string
  label: string
  bg: string
  fg: string
}

export const BADGES: BadgeStyle[] = [
  { id: 'subscribe', label: 'SUBSCRIBE', bg: '#ef4444', fg: '#ffffff' },
  { id: 'follow', label: 'FOLLOW', bg: '#6366f1', fg: '#ffffff' },
  { id: 'like', label: '❤ LIKE', bg: '#ec4899', fg: '#ffffff' },
  { id: 'new', label: 'NEW', bg: '#facc15', fg: '#111111' },
  { id: 'wow', label: 'WOW!', bg: '#f97316', fg: '#ffffff' },
  { id: 'lol', label: 'LOL', bg: '#22c55e', fg: '#ffffff' },
  { id: 'omg', label: 'OMG', bg: '#a855f7', fg: '#ffffff' },
  { id: 'sale', label: 'SALE', bg: '#111827', fg: '#facc15' },
  { id: 'live', label: '● LIVE', bg: '#dc2626', fg: '#ffffff' },
  { id: 'fa_salam', label: 'سلام', bg: '#0ea5e9', fg: '#ffffff' },
  { id: 'fa_tabrik', label: 'تبریک!', bg: '#f43f5e', fg: '#ffffff' },
  { id: 'fa_mamnoon', label: 'ممنون ❤', bg: '#8b5cf6', fg: '#ffffff' },
]

export const SHAPES = ['arrow', 'circle', 'heart', 'star', 'check', 'cross', 'bubble', 'underline'] as const
export type ShapeId = (typeof SHAPES)[number]

function toBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not draw sticker'))), 'image/png'),
  )
}

export async function emojiSticker(emoji: string): Promise<Blob> {
  const c = document.createElement('canvas')
  c.width = c.height = 320
  const ctx = c.getContext('2d')!
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.font = '240px "Noto Color Emoji","Apple Color Emoji","Segoe UI Emoji",sans-serif'
  ctx.fillText(emoji, 160, 176)
  return toBlob(c)
}

export async function badgeSticker(badge: BadgeStyle): Promise<Blob> {
  await document.fonts?.load('900 96px Vazirmatn').catch(() => undefined)
  const c = document.createElement('canvas')
  const ctx = c.getContext('2d')!
  const font = '900 96px Vazirmatn, Inter, sans-serif'
  ctx.font = font
  const w = Math.ceil(ctx.measureText(badge.label).width) + 110
  c.width = w
  c.height = 170
  const g = c.getContext('2d')!
  g.fillStyle = badge.bg
  g.shadowColor = 'rgba(0,0,0,0.35)'
  g.shadowBlur = 16
  g.shadowOffsetY = 6
  g.beginPath()
  g.roundRect(10, 10, w - 20, 140, 70)
  g.fill()
  g.shadowColor = 'transparent'
  g.fillStyle = badge.fg
  g.font = font
  g.textAlign = 'center'
  g.textBaseline = 'middle'
  g.direction = /[؀-ۿ]/.test(badge.label) ? 'rtl' : 'ltr'
  g.fillText(badge.label, w / 2, 86)
  return toBlob(c)
}

export async function shapeSticker(shape: ShapeId, color: string): Promise<Blob> {
  const c = document.createElement('canvas')
  c.width = c.height = 400
  const g = c.getContext('2d')!
  g.strokeStyle = color
  g.fillStyle = color
  g.lineWidth = 26
  g.lineCap = 'round'
  g.lineJoin = 'round'
  g.shadowColor = 'rgba(0,0,0,0.4)'
  g.shadowBlur = 12
  switch (shape) {
    case 'arrow':
      g.beginPath()
      g.moveTo(50, 200)
      g.lineTo(330, 200)
      g.moveTo(230, 100)
      g.lineTo(340, 200)
      g.lineTo(230, 300)
      g.stroke()
      break
    case 'circle':
      g.beginPath()
      g.ellipse(200, 200, 160, 140, 0, 0, Math.PI * 2)
      g.stroke()
      break
    case 'heart':
      g.beginPath()
      g.moveTo(200, 350)
      g.bezierCurveTo(-40, 190, 90, 20, 200, 120)
      g.bezierCurveTo(310, 20, 440, 190, 200, 350)
      g.fill()
      break
    case 'star': {
      g.beginPath()
      for (let i = 0; i < 10; i++) {
        const r = i % 2 === 0 ? 180 : 75
        const a = -Math.PI / 2 + (i * Math.PI) / 5
        g.lineTo(200 + r * Math.cos(a), 205 + r * Math.sin(a))
      }
      g.closePath()
      g.fill()
      break
    }
    case 'check':
      g.lineWidth = 40
      g.beginPath()
      g.moveTo(70, 210)
      g.lineTo(165, 305)
      g.lineTo(340, 100)
      g.stroke()
      break
    case 'cross':
      g.lineWidth = 40
      g.beginPath()
      g.moveTo(90, 90)
      g.lineTo(310, 310)
      g.moveTo(310, 90)
      g.lineTo(90, 310)
      g.stroke()
      break
    case 'bubble':
      g.beginPath()
      g.roundRect(30, 50, 340, 230, 60)
      g.moveTo(110, 270)
      g.lineTo(80, 360)
      g.lineTo(190, 275)
      g.fill()
      break
    case 'underline':
      g.lineWidth = 30
      g.beginPath()
      g.moveTo(30, 230)
      g.quadraticCurveTo(200, 170, 370, 215)
      g.stroke()
      break
  }
  return toBlob(c)
}
