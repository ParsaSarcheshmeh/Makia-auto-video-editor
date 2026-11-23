import React, { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Check, ChevronDown, Search } from 'lucide-react'

/**
 * The studio's own drop-down menu, used everywhere instead of the browser's `<select>`.
 *
 * Why not `<select>`: its open list is drawn by the operating system, not the page. In the desktop app (WebKitGTK) a
 * light system theme paints the box and the list white, and the studio's light text on top of it disappears. A drawn
 * menu looks the same in the desktop app, in every browser and on a phone.
 *
 * How it works:
 * - The closed menu is a `<button>` showing the chosen option's label. Each call site keeps its own box classes
 *   (`className`), so a menu sits in its panel the way the old `<select>` did.
 * - The open list is drawn in a portal on `document.body` with `position: fixed`, so a panel with `overflow: hidden`
 *   or a modal cannot clip it. It opens below the button, or above when there is more room there, and follows the button
 *   when the window resizes. It closes when the panel holding the button scrolls (the button would move away from
 *   it), on a click outside, on Escape or on Tab.
 * - Keyboard focus stays on the button while the list is open; the highlighted row is announced through
 *   `aria-activedescendant` (the WAI-ARIA "select-only combobox" pattern). Lists longer than `SEARCH_FROM` rows get a
 *   search box at the top, which takes the focus instead.
 * - Keys handled here stop at the menu: the studio's window-wide shortcuts (Space plays, J/K/L shuttle, arrows step
 *   frames) must not fire while someone is choosing from a menu, just as they did not fire on a focused `<select>`.
 *
 * Options are plain data, `{ value, label }`, with optional `hint` (a dimmer second line), `disabled`, `style` (for
 * example a font menu that shows each font in itself) and `group` (consecutive options with the same group are shown
 * under one heading, like `<optgroup>`). The value can be a string or a number and comes back as the same type.
 *
 * A menu that only runs an action (for example "Add an effect…") passes a `value` that is not among the options:
 * the button then shows `placeholder`, and picking an entry calls `onChange` without the menu keeping it.
 *
 * Example:
 *   <Select value={fps} onChange={setFps} ariaLabel="Frame rate"
 *     options={[{ value: 0, label: 'Original' }, { value: 30, label: '30 fps' }]} />
 */

export interface SelectOption<V extends string | number> {
  value: V
  label: string
  hint?: string
  disabled?: boolean
  style?: React.CSSProperties
  group?: string
}

interface SelectProps<V extends string | number> {
  value: V
  options: SelectOption<V>[]
  onChange: (value: V) => void
  /** Box classes for the closed menu (background, border, padding, text size, width). */
  className?: string
  /** Shown on the button when `value` is not one of the options. */
  placeholder?: string
  disabled?: boolean
  ariaLabel?: string
  title?: string
  /** Style for the label on the closed button (for example the chosen font). */
  labelStyle?: React.CSSProperties
}

/** From this many options on, the open list starts with a search box. */
const SEARCH_FROM = 12
/** Gap kept between the list and the window edge, in pixels. */
const EDGE = 8
/** The open list is never taller than this. */
const MAX_LIST = 320
/** Type-ahead letters typed within this many milliseconds are read as one word. */
const TYPE_AHEAD_MS = 600

const fallbackBox = 'w-full bg-ink-950 border border-ink-700 rounded-lg px-2.5 py-1.5 text-xs text-ink-100'

interface Place {
  left: number
  top?: number
  bottom?: number
  minWidth: number
  maxHeight: number
  up: boolean
}

/** Where the open list goes: under the button, or above it when there is clearly more room above. */
function placeFor(button: HTMLElement): Place {
  const r = button.getBoundingClientRect()
  const below = window.innerHeight - r.bottom - EDGE
  const above = r.top - EDGE
  const up = below < Math.min(MAX_LIST, 200) && above > below
  const room = Math.max(120, up ? above : below)
  const minWidth = Math.min(r.width, window.innerWidth - EDGE * 2)
  const left = Math.max(EDGE, Math.min(r.left, window.innerWidth - minWidth - EDGE))
  return up
    ? { left, bottom: window.innerHeight - r.top + 4, minWidth, maxHeight: Math.min(MAX_LIST, room - 4), up }
    : { left, top: r.bottom + 4, minWidth, maxHeight: Math.min(MAX_LIST, room - 4), up }
}

/** The rows a search shows, as indexes into `options` (so a row keeps its identity while the list is filtered). */
function rowsMatching<V extends string | number>(options: SelectOption<V>[], query: string): number[] {
  const q = query.trim().toLowerCase()
  const all = options.map((_, i) => i)
  if (!q) return all
  return all.filter((i) => `${options[i].label} ${options[i].hint ?? ''} ${options[i].group ?? ''}`.toLowerCase().includes(q))
}

export function Select<V extends string | number>({
  value, options, onChange, className, placeholder = 'Choose…', disabled, ariaLabel, title, labelStyle,
}: SelectProps<V>) {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(-1)
  const [query, setQuery] = useState('')
  const [place, setPlace] = useState<Place | null>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const popRef = useRef<HTMLDivElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const typed = useRef({ text: '', at: 0 })
  // When a click outside closed the list, the same click may land on a <label> around the button and click it again.
  const closedByOutside = useRef(0)
  const id = useId()

  const chosen = options.findIndex((o) => o.value === value)
  const searchable = options.length >= SEARCH_FROM
  const shown = useMemo(() => rowsMatching(options, query), [options, query])

  // A menu that becomes disabled while open (for example its panel lost owner rights) closes. This is decided while
  // rendering, the way React recommends for state that follows a prop, so the list never shows for a disabled menu.
  const [wasDisabled, setWasDisabled] = useState(disabled)
  if (disabled !== wasDisabled) {
    setWasDisabled(disabled)
    if (disabled) setOpen(false)
  }

  const usable = useCallback((i: number) => i >= 0 && i < options.length && !options[i].disabled, [options])

  const close = useCallback((refocus = true) => {
    setOpen(false)
    setQuery('')
    if (refocus) buttonRef.current?.focus({ preventScroll: true })
  }, [])

  const openList = useCallback(() => {
    if (disabled || !buttonRef.current) return
    setPlace(placeFor(buttonRef.current))
    setActive(usable(chosen) ? chosen : options.findIndex((o) => !o.disabled))
    setQuery('')
    setOpen(true)
  }, [disabled, chosen, options, usable])

  const pick = useCallback((i: number) => {
    if (!usable(i)) return
    close()
    if (options[i].value !== value) onChange(options[i].value)
  }, [usable, close, options, value, onChange])

  // Moves the highlight `step` usable rows through the shown rows, stopping at the ends (disabled rows are skipped).
  const move = useCallback((step: number) => {
    const rows = shown.filter(usable)
    if (!rows.length) return
    const at = rows.indexOf(active)
    const next = at === -1 ? (step > 0 ? 0 : rows.length - 1) : Math.max(0, Math.min(rows.length - 1, at + step))
    setActive(rows[next])
  }, [shown, active, usable])

  const edge = useCallback((last: boolean) => {
    const rows = shown.filter(usable)
    if (rows.length) setActive(last ? rows[rows.length - 1] : rows[0])
  }, [shown, usable])

  // Type-ahead, like a native menu: letters typed quickly jump to the first option starting with them.
  const typeAhead = useCallback((ch: string) => {
    const now = Date.now()
    const t = typed.current
    t.text = now - t.at < TYPE_AHEAD_MS ? t.text + ch.toLowerCase() : ch.toLowerCase()
    t.at = now
    // A repeated single letter cycles through the options starting with it; a longer word may stay on the current one.
    const word = t.text.split('').every((c) => c === t.text[0]) ? t.text[0] : t.text
    const n = options.length
    const start = (open ? active : chosen) + (word.length > 1 ? 0 : 1)
    const order = options.map((_, i) => (((start + i) % n) + n) % n)
    const hit = order.find((i) => usable(i) && options[i].label.toLowerCase().startsWith(word))
    if (hit === undefined) return
    if (open) setActive(hit)
    else if (options[hit].value !== value) onChange(options[hit].value)
  }, [open, active, chosen, options, usable, value, onChange])

  // Space while typing a name ("new y…") is part of the name; otherwise it picks the highlighted row.
  const onSpace = useCallback(() => {
    if (Date.now() - typed.current.at < TYPE_AHEAD_MS) typeAhead(' ')
    else pick(active)
  }, [typeAhead, pick, active])

  // One key handler for the button and the search box. Returns true when the key was used.
  const onKey = (e: React.KeyboardEvent, fromSearch: boolean): boolean => {
    if (e.ctrlKey || e.metaKey) return false
    if (!open) {
      if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(e.key)) {
        openList()
        return true
      }
      if (!fromSearch && e.key.length === 1 && !e.altKey) {
        typeAhead(e.key)
        return true
      }
      return false
    }
    switch (e.key) {
      case 'ArrowDown': move(1); return true
      case 'ArrowUp': move(-1); return true
      case 'PageDown': move(8); return true
      case 'PageUp': move(-8); return true
      case 'Home': if (fromSearch) return false; edge(false); return true
      case 'End': if (fromSearch) return false; edge(true); return true
      case 'Enter': pick(active); return true
      case 'Escape': close(); return true
      case 'Tab': close(false); return false
      case ' ':
        if (fromSearch) return false
        onSpace()
        return true
      default:
        if (!fromSearch && e.key.length === 1 && !e.altKey) {
          typeAhead(e.key)
          return true
        }
        return false
    }
  }

  const handleKey = (fromSearch: boolean) => (e: React.KeyboardEvent) => {
    if (onKey(e, fromSearch)) {
      e.preventDefault()
      e.stopPropagation()
    } else if (open || !fromSearch) {
      // Letters typed into the search box, and any key on a focused menu, stay away from the window shortcuts.
      if (!(e.ctrlKey || e.metaKey) && e.key !== 'Tab' && !(e.key === 'Escape' && !open)) e.stopPropagation()
    }
  }

  // While the list is open: a click outside or the window losing focus closes it, and so does a scroll that moves the
  // button; a resize moves the list along with the button.
  useLayoutEffect(() => {
    if (!open) return
    const outside = (e: Event) => {
      const t = e.target as Node | null
      if (t && (popRef.current?.contains(t) || buttonRef.current?.contains(t))) return
      closedByOutside.current = Date.now()
      close(false)
    }
    // Only a scroll that carries the button away closes the list: the page itself, or a panel the button sits in.
    // Scrolling the list, or some unrelated box elsewhere on the page, leaves it open.
    const moved = (e: Event) => {
      const t = e.target
      const button = buttonRef.current
      if (!button) return
      if (t === document || t === window || (t instanceof Node && !popRef.current?.contains(t) && t.contains(button))) close(false)
    }
    // A resize (a phone's keyboard opening for the search box, a window dragged wider) moves the list with the button.
    const resized = () => buttonRef.current && setPlace(placeFor(buttonRef.current))
    const shut = () => close(false)
    document.addEventListener('pointerdown', outside, true)
    window.addEventListener('scroll', moved, true)
    window.addEventListener('resize', resized)
    window.visualViewport?.addEventListener('resize', resized)
    window.addEventListener('blur', shut)
    return () => {
      document.removeEventListener('pointerdown', outside, true)
      window.removeEventListener('scroll', moved, true)
      window.removeEventListener('resize', resized)
      window.visualViewport?.removeEventListener('resize', resized)
      window.removeEventListener('blur', shut)
    }
  }, [open, close])

  // The search box takes the focus on devices with a mouse; on a phone that would pop the keyboard over the list.
  useEffect(() => {
    if (open && searchable && window.matchMedia?.('(pointer: fine)').matches) searchRef.current?.focus({ preventScroll: true })
  }, [open, searchable])

  // Keep the highlighted row visible while moving through a long list.
  useLayoutEffect(() => {
    if (!open || active < 0) return
    const row = listRef.current?.querySelector<HTMLElement>(`[data-index="${active}"]`)
    row?.scrollIntoView({ block: 'nearest' })
  }, [open, active])

  // Filters the list; the highlight moves to the first row left when its own row is filtered away.
  const search = (text: string) => {
    setQuery(text)
    const rows = rowsMatching(options, text)
    if (!rows.includes(active)) {
      const first = rows.find(usable)
      if (first !== undefined) setActive(first)
    }
  }

  const current = chosen >= 0 ? options[chosen] : null
  const listId = `${id}-list`
  const rowId = (i: number) => `${id}-opt-${i}`

  // The rows are only built while the list is open: a page can hold dozens of closed menus.
  const rows: React.ReactNode[] = []
  let lastGroup: string | undefined
  for (const i of open ? shown : []) {
    const o = options[i]
    if (o.group && o.group !== lastGroup) {
      rows.push(
        <div key={`g-${i}`} role="presentation" className="px-2.5 pt-2 pb-1 text-[10px] font-semibold uppercase tracking-wide text-ink-500 select-none">
          {o.group}
        </div>,
      )
    }
    lastGroup = o.group
    const selected = i === chosen
    const lit = i === active
    rows.push(
      <div
        key={i}
        id={rowId(i)}
        data-index={i}
        role="option"
        aria-selected={selected}
        aria-disabled={o.disabled || undefined}
        onPointerMove={() => !o.disabled && active !== i && setActive(i)}
        onMouseDown={(e) => e.preventDefault()}
        onClick={(e) => {
          e.stopPropagation()
          pick(i)
        }}
        className={`flex items-start gap-2 rounded-md px-2.5 py-1.5 text-xs leading-snug ${
          o.disabled ? 'text-ink-600 cursor-not-allowed' : lit ? 'bg-signal-500/15 text-white cursor-pointer shadow-[inset_2px_0_0_var(--color-signal-400)]' : 'text-ink-200 cursor-pointer'
        } ${o.group ? 'ps-4' : ''}`}
      >
        <span className="min-w-0 flex-1">
          <span className="block break-words" dir="auto" style={o.style}>{o.label}</span>
          {o.hint && <span className="block text-[10px] text-ink-500" dir="auto">{o.hint}</span>}
        </span>
        <Check className={`w-3.5 h-3.5 mt-px shrink-0 text-signal-300 ${selected ? '' : 'invisible'}`} aria-hidden />
      </div>,
    )
  }

  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-activedescendant={open && active >= 0 && !searchable ? rowId(active) : undefined}
        aria-label={ariaLabel}
        title={title}
        disabled={disabled}
        // A press that starts on the button is never the tail of an outside click (see closedByOutside).
        onPointerDown={() => (closedByOutside.current = 0)}
        onClick={() => {
          if (open) close()
          else if (Date.now() - closedByOutside.current > 400) openList()
        }}
        onKeyDown={handleKey(false)}
        className={`${className ?? fallbackBox} inline-flex items-center gap-1.5 text-left cursor-pointer transition-colors hover:border-ink-500 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:border-ink-700 ${
          open ? '!border-signal-500' : ''
        }`}
      >
        <span className={`min-w-0 flex-1 truncate ${current ? '' : 'text-ink-500'}`} dir="auto" style={labelStyle}>
          {current ? current.label : placeholder}
        </span>
        <ChevronDown className={`w-3.5 h-3.5 shrink-0 text-ink-400 transition-transform duration-150 ${open ? 'rotate-180' : ''}`} aria-hidden />
      </button>
      {open && place &&
        createPortal(
          <div
            ref={popRef}
            className={`vs-select-pop glass fixed z-[200] flex flex-col overflow-hidden rounded-xl ${place.up ? 'vs-select-up' : ''}`}
            style={{
              left: place.left, top: place.top, bottom: place.bottom, minWidth: place.minWidth,
              maxWidth: `min(28rem, calc(100vw - ${EDGE * 2}px))`, maxHeight: place.maxHeight,
            }}
            // React passes events from a portal up to the menu's parents; a click here is not a click on them.
            onClick={(e) => e.stopPropagation()}
            onMouseDown={(e) => e.stopPropagation()}
            onPointerDown={(e) => e.stopPropagation()}
          >
            {searchable && (
              <div className="flex items-center gap-1.5 border-b border-ink-800 px-2.5 py-1.5">
                <Search className="w-3.5 h-3.5 shrink-0 text-ink-500" aria-hidden />
                <input
                  ref={searchRef}
                  value={query}
                  onChange={(e) => search(e.target.value)}
                  onKeyDown={handleKey(true)}
                  placeholder="Search…"
                  aria-label="Search the list"
                  aria-controls={listId}
                  aria-activedescendant={active >= 0 ? rowId(active) : undefined}
                  dir="auto"
                  // The app-wide :focus-visible ring is plain CSS and outranks Tailwind's classes; the open list is
                  // already the sign of where the keyboard is, so the box inside it draws no second ring.
                  style={{ outline: 'none' }}
                  className="min-w-0 flex-1 bg-transparent text-xs text-ink-100 placeholder:text-ink-600"
                />
              </div>
            )}
            <div ref={listRef} id={listId} role="listbox" aria-label={ariaLabel} className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-1">
              {rows.length ? rows : <div className="px-2.5 py-2 text-xs text-ink-500">Nothing matches “{query}”.</div>}
            </div>
          </div>,
          document.body,
        )}
    </>
  )
}
