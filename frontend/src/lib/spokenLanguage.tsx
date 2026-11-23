import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { getJSON } from './api'
import { LANGUAGES } from './ai'
import { toast } from './toast'
import { Select } from '../components/Select'

/**
 * The language spoken in the video on screen, shared by every panel (transcription, Auto Edit, proofreading, highlights).
 *
 * How it is chosen: by default it FOLLOWS THE VIDEO. Each video that opens is listened to once by the server
 * (`/api/media/spoken-language`, Whisper small on the processor, about a second) and a sure answer becomes the language.
 * Picking a language in any "spoken language" menu PINS it: from then on every video uses that language until
 * "Detect from the video" is picked again. The browser's own language is only the starting value before anything is heard.
 *
 * Why not the browser language: a Persian lesson opened in an English browser was handled as English, which skipped the
 * Persian recogniser and roughly doubled the subtitle mistakes.
 *
 * Stored: `vse:lang` (the last language in use) and `vse:lang-pinned` ("1" when chosen by hand). Older pages saved
 * `vse:lang` without knowing whether a person chose it, so it is NOT treated as pinned.
 */

/** The menu value that means "follow the video". */
export const DETECT = 'auto'
/** How sure the server's guess must be to change the language (speech scores 0.86-0.995; music stays under 0.45). */
export const SURE = 0.6

export interface SpokenGuess {
  language: string | null
  probability: number
  why?: string
}

export interface SpokenLanguage {
  /** The language in use, always a real code such as "fa". */
  language: string
  /** True when chosen by hand; false while following the video. */
  pinned: boolean
  /** What was heard in the video on screen, when known. */
  guess: SpokenGuess | null
  /** True while the video on screen is being listened to. */
  checking: boolean
  /** A code pins that language; DETECT goes back to following the video. */
  choose: (code: string) => void
  /** Tell it which video is on screen (null when none). */
  follow: (path: string | null) => void
}

const read = (key: string): string | null => {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}
const write = (key: string, value: string | null) => {
  try {
    if (value === null) localStorage.removeItem(key)
    else localStorage.setItem(key, value)
  } catch {
    /* non-fatal: private windows may refuse storage */
  }
}

const known = (code: string | null | undefined): code is string => !!code && LANGUAGES.some((l) => l.code === code)
export const languageName = (code: string | null | undefined) => LANGUAGES.find((l) => l.code === code)?.name.replace(/ \(.*\)$/, '') || code || ''

function startLanguage(): string {
  const saved = read('vse:lang')
  if (known(saved)) return saved
  const browser = (navigator.language || 'en').split('-')[0].toLowerCase()
  return known(browser) ? browser : 'en'
}

const Ctx = createContext<SpokenLanguage>({
  language: 'en', pinned: false, guess: null, checking: false, choose: () => undefined, follow: () => undefined,
})

export const SpokenLanguageProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [language, setLanguage] = useState<string>(startLanguage)
  const [pinned, setPinned] = useState<boolean>(() => read('vse:lang-pinned') === '1')
  const [path, setPath] = useState<string | null>(null)
  const [guesses, setGuesses] = useState<Record<string, SpokenGuess>>({})
  const [checking, setChecking] = useState(false)
  const warned = useRef(new Set<string>())

  const use = useCallback((code: string) => {
    setLanguage(code)
    write('vse:lang', code)
  }, [])

  // Listen to each new video once.
  useEffect(() => {
    if (!path || guesses[path]) return
    let alive = true
    setChecking(true)
    getJSON<SpokenGuess>(`/api/media/spoken-language?path=${encodeURIComponent(path)}`)
      .then((g) => alive && setGuesses((all) => ({ ...all, [path]: g })))
      .catch(() => alive && setGuesses((all) => ({ ...all, [path]: { language: null, probability: 0, why: 'Could not listen to this video.' } })))
      .finally(() => alive && setChecking(false))
    return () => {
      alive = false
    }
  }, [path, guesses])

  const guess = path ? guesses[path] || null : null
  const sure = !!guess && known(guess.language) && guess.probability >= SURE

  // Follow the video, or (when pinned) say once per video that it sounds like another language.
  useEffect(() => {
    if (!guess || !sure || !path) return
    const heard = guess.language as string
    if (!pinned) {
      if (heard !== language) use(heard)
    } else if (heard !== language && !warned.current.has(path)) {
      warned.current.add(path)
      toast.info(`This video sounds like ${languageName(heard)}, but the spoken language is set to ${languageName(language)}. Pick “Detect from the video” or ${languageName(heard)} in the language menu if that is wrong.`)
    }
  }, [guess, sure, path, pinned, language, use])

  const choose = useCallback((code: string) => {
    if (code === DETECT) {
      setPinned(false)
      write('vse:lang-pinned', null)
      if (guess && known(guess.language) && guess.probability >= SURE) use(guess.language)
      return
    }
    setPinned(true)
    write('vse:lang-pinned', '1')
    use(code)
  }, [guess, use])

  const value = useMemo<SpokenLanguage>(() => ({ language, pinned, guess, checking, choose, follow: setPath }), [language, pinned, guess, checking, choose])
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export const useSpokenLanguage = () => useContext(Ctx)

/**
 * The "language spoken in the video" menu, the same everywhere. Its first entry follows the video and shows what was heard:
 * "Detect from the video · Persian", "Detect from the video (listening…)", or "(not heard: using English)".
 */
export const SpokenLanguageSelect: React.FC<{ className?: string; label?: string }> = ({ className, label = 'Language spoken in the video' }) => {
  const { language, pinned, guess, checking, choose } = useSpokenLanguage()
  const heard = guess && known(guess.language) && guess.probability >= SURE ? languageName(guess.language) : ''
  const detectText = checking ? 'Detect from the video (listening…)' : heard ? `Detect from the video · ${heard}` : `Detect from the video (using ${languageName(language)})`
  return (
    <Select
      className={className}
      value={pinned ? language : DETECT}
      onChange={choose}
      ariaLabel={label}
      title={guess?.why || undefined}
      options={[{ value: DETECT, label: detectText }, ...LANGUAGES.map((l) => ({ value: l.code, label: l.name }))]}
    />
  )
}
