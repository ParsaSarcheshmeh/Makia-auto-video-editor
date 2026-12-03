/**
 * The studio's colour looks. A look replaces only the `signal` colour scale (src/index.css, `[data-theme]`); the
 * graphite surfaces and the light text stay. The default is the site's own pink; the others are quieter accents for
 * anyone who wants the studio to follow a different brand. The choice is kept in this browser (`vse:look`) and
 * index.html applies it before the first paint, so the page never flashes the default look.
 */

export type Look = 'makia' | 'aurora' | 'orchid' | 'moss' | 'graphite'

export const LOOKS: { id: Look; name: string; hint: string; swatch: [string, string, string] }[] = [
  { id: 'makia', name: 'Makia', hint: 'The site pink', swatch: ['#f4659b', '#c91864', '#7f0e41'] },
  { id: 'aurora', name: 'Aurora', hint: 'Cool teal', swatch: ['#1dc0cf', '#18a1ae', '#0b818b'] },
  { id: 'orchid', name: 'Orchid', hint: 'Soft violet', swatch: ['#bb92fe', '#a36df0', '#8254c4'] },
  { id: 'moss', name: 'Moss', hint: 'Calm green', swatch: ['#88bd58', '#69a229', '#508213'] },
  { id: 'graphite', name: 'Graphite', hint: 'No colour, only light', swatch: ['#ababab', '#8f8f8f', '#717171'] },
]

export const LOOK_KEY = 'vse:look'
export const DEFAULT_LOOK: Look = 'makia'

/** The look named by a stored value, or the default for anything that is not one of ours. */
export function parseLook(value: unknown): Look {
  return LOOKS.some((l) => l.id === value) ? (value as Look) : DEFAULT_LOOK
}

export function currentLook(): Look {
  try {
    return parseLook(localStorage.getItem(LOOK_KEY))
  } catch {
    return DEFAULT_LOOK
  }
}

/** Switches the whole page to `look` and remembers it. The default look is the absence of the attribute. */
export function applyLook(look: Look): void {
  const root = document.documentElement
  if (look === DEFAULT_LOOK) delete root.dataset.theme
  else root.dataset.theme = look
  try {
    localStorage.setItem(LOOK_KEY, look)
  } catch {
    /* storage blocked: the look lasts until the page is closed */
  }
}

/** Desktop surface preference, independent of the colour accent. CSS follows OS changes live. */
export type Appearance = 'system' | 'light' | 'dark'
export const APPEARANCE_KEY = 'vse:appearance'

export function parseAppearance(value: unknown): Appearance {
  return value === 'light' || value === 'dark' ? value : 'system'
}

export function currentAppearance(): Appearance {
  try {
    return parseAppearance(localStorage.getItem(APPEARANCE_KEY))
  } catch {
    return 'system'
  }
}

export function applyAppearance(appearance: Appearance): void {
  document.documentElement.dataset.appearance = appearance
  try {
    localStorage.setItem(APPEARANCE_KEY, appearance)
  } catch {
    /* The setting still applies for this session. */
  }
}
