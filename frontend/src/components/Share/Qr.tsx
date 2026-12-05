import React, { useEffect, useState } from 'react'
import QRCode from 'qrcode'

/**
 * A QR code for `text`, drawn white-on-white so any camera can read it: the studio's dark page puts a white card behind it
 * (a code printed on graphite is a code half the phones refuse to see).
 */
export const Qr: React.FC<{ text: string; size?: number; className?: string }> = ({ text, size = 208, className = '' }) => {
  // Kept with the text it was drawn for: a code for the previous address is never shown while the new one is drawn.
  const [drawn, setDrawn] = useState({ text: '', src: '' })
  const src = drawn.text === text ? drawn.src : ''
  useEffect(() => {
    if (!text) return
    let live = true
    QRCode.toDataURL(text, {
      margin: 1,
      width: size,
      errorCorrectionLevel: 'M',
      color: { dark: '#101113', light: '#ffffff' },
    })
      .then((data) => live && setDrawn({ text, src: data }))
      .catch(() => live && setDrawn({ text, src: '' }))
    return () => {
      live = false
    }
  }, [text, size])
  if (!src) return <div className={`bg-white/90 rounded-xl animate-pulse ${className}`} style={{ width: size, height: size }} aria-hidden />
  return <img src={src} width={size} height={size} alt={`QR code for ${text}`} className={`rounded-xl bg-white p-1 ${className}`} />
}
