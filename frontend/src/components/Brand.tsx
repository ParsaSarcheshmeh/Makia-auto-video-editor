import React, { useId } from 'react'

/** The seven bars of a broadcast test card, softened so they sit on a dark surface (the mark and the empty player use them). */
const COLOR_BARS = ['#e9e4da', '#e8c547', '#3fc5cf', '#4cc577', '#d65bb0', '#ee5545', '#5470f0']

/**
 * Legacy mark kept for the compact web header: the colour bars a monitor shows before the picture starts, over a one-line timeline with its
 * playhead. The frame and the timeline follow the chosen look (the `signal` colour); the bars never change, they are
 * what makes it read as video at a glance.
 */
export const BrandMark: React.FC<{ size?: number; className?: string }> = ({ size = 32, className }) => {
  const id = useId().replace(/:/g, '')
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" className={className} role="img" aria-label="Makia-auto-video-editor">
      <defs>
        <linearGradient id={`${id}f`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--color-ink-800)" />
          <stop offset="1" stopColor="var(--color-ink-950)" />
        </linearGradient>
        <linearGradient id={`${id}p`} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="var(--color-signal-600)" />
          <stop offset="1" stopColor="var(--color-signal-400)" />
        </linearGradient>
      </defs>
      <rect x="0.5" y="0.5" width="31" height="31" rx="8.5" fill={`url(#${id}f)`} stroke="rgb(255 244 230 / 0.16)" />
      {COLOR_BARS.map((c, i) => (
        <rect key={c} x={5 + i * 3.2} y="6.5" width="2.6" height="12.5" rx="0.6" fill={c} opacity="0.92" />
      ))}
      <rect x="5" y="23.4" width="22" height="2" rx="1" fill="rgb(255 244 230 / 0.14)" />
      <rect x="5" y="23.4" width="13.5" height="2" rx="1" fill={`url(#${id}p)`} />
      <circle cx="18.5" cy="24.4" r="2.1" fill="var(--color-signal-300)" stroke="rgb(0 0 0 / 0.45)" strokeWidth="0.6" />
    </svg>
  )
}

/** The desktop studio and Linux launcher share the original, fixed-colour application mark. */
export const DesktopBrandMark: React.FC<{ size?: number; className?: string }> = ({ size = 32, className }) => (
  <img src="/favicon.svg" width={size} height={size} className={className} alt="Makia-auto-video-editor" draggable={false} />
)

/** "Makia-auto-video-editor": the site's wordmark weight, with the middle word in the signal colour. */
export const Wordmark: React.FC<{ className?: string }> = ({ className = '' }) => (
  <span className={`items-baseline whitespace-nowrap ${className}`}>
    <span className="font-sans text-[17px] font-bold leading-none tracking-[-0.01em] text-ink-50">
      Makia-<span className="text-signal-300">auto</span>-video-editor
    </span>
  </span>
)

/**
 * A broadcast test card, used where there is no picture yet (the empty player). Pure CSS: the bars, the strip under them
 * and a dark lower third that carries the words. `children` is drawn in that lower third.
 */
export const TestCard: React.FC<{ children?: React.ReactNode; className?: string }> = ({ children, className = '' }) => (
  <div className={`relative aspect-video w-full overflow-hidden rounded-xl monitor bg-ink-950 ${className}`} aria-hidden={children ? undefined : true}>
    <div className="absolute inset-x-0 top-0 h-[66%] flex opacity-90">
      {COLOR_BARS.map((c) => (
        <div key={c} className="flex-1" style={{ background: c }} />
      ))}
    </div>
    <div className="absolute inset-x-0 top-[66%] h-[9%] flex opacity-90">
      {['#5470f0', '#0a0907', '#d65bb0', '#0a0907', '#3fc5cf', '#0a0907', '#e9e4da'].map((c, i) => (
        <div key={i} className="flex-1" style={{ background: c }} />
      ))}
    </div>
    <div className="absolute inset-x-0 bottom-0 h-[25%] flex items-center justify-center bg-ink-950">{children}</div>
    <div className="scanlines absolute inset-0 pointer-events-none" />
  </div>
)
