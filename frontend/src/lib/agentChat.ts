import { chatAgent, discardTurn, type AgentTurn } from './agent'

/**
 * The assistant's conversation, kept outside the panel component.
 *
 * The panel is unmounted whenever another studio tab is opened, and a turn takes one to five minutes: state that lived
 * in the component was destroyed by a single tab switch, taking the answer (and the running request) with it. This
 * small store lives as long as the page: the panel subscribes to it, sends start here, and the result is written down
 * whether or not the panel is on screen.
 */

export interface ChatLine {
  role: 'user' | 'agent'
  text: string
  turn?: AgentTurn
  /** The message could not be answered (a red line, not a reply). */
  failed?: boolean
}

export interface ChatState {
  lines: ChatLine[]
  busy: boolean
  /** The turn ids that are already in the project, so Apply does not push the same answer twice. */
  applied: string[]
  /** The composer's text, kept so a failure does not eat what was typed. */
  draft: string
  /** What the project looked like when each question was asked, so an answer can tell whether it is still about it. */
  askedAbout: Record<string, string>
}

/**
 * One line that stands for everything the assistant can change. Two projects print the same exactly when the answer
 * made from one still fits the other, which is what "the project changed while this answer was being made" means.
 */
export const projectPrint = (p: Record<string, unknown> | null) =>
  p ? JSON.stringify([p.captions, p.overlays, p.texts, p.tracks, p.edit]) : ''

let state: ChatState = { lines: [], busy: false, applied: [], draft: '', askedAbout: {} }
let controller: AbortController | null = null
const listeners = new Set<() => void>()

const write = (next: Partial<ChatState>) => {
  state = { ...state, ...next }
  for (const fn of listeners) fn()
}

export const chatStore = {
  get: () => state,
  subscribe(fn: () => void) {
    listeners.add(fn)
    return () => listeners.delete(fn)
  },
  setDraft: (draft: string) => write({ draft }),
  markApplied: (turnId: string) => write({ applied: [...state.applied, turnId] }),
  /** Drop the "already applied" mark, e.g. after Undo put the project back. */
  unmarkApplied: (turnId: string) => write({ applied: state.applied.filter((id) => id !== turnId) }),
  clear: () => write({ lines: [], applied: [], askedAbout: {} }),

  /** Ask the agent for one turn. Resolves when the answer is written, or the request failed or was cancelled. */
  async send(body: Parameters<typeof chatAgent>[0]): Promise<void> {
    if (state.busy) return
    write({ busy: true, draft: '' })
    const cancel = new AbortController()
    controller = cancel
    const message = body.message
    write({ lines: [...state.lines, { role: 'user', text: message }] })
    try {
      const turn = await chatAgent(body, cancel.signal)
      // The project the question was about, not the answer: that is what the answer is stale against.
      write({ lines: [...state.lines, { role: 'agent', text: turn.reply, turn }],
              askedAbout: { ...state.askedAbout, [turn.id]: projectPrint(body.project) } })
    } catch (err) {
      const aborted = cancel.signal.aborted
      const why = aborted ? 'Stopped.' : err instanceof Error ? err.message : String(err)
      write({
        lines: [...state.lines, { role: 'agent', text: why, failed: !aborted }],
        draft: aborted ? state.draft : message,       // give the words back so they can be sent again
      })
    } finally {
      controller = null
      write({ busy: false })
    }
  },

  /** Stop the request in flight. The model's own work is cancelled; nothing is applied. */
  cancel() {
    controller?.abort()
  },

  /** Throw a turn away on the server too, so it is not left in the cache folder. */
  async drop(turnId: string): Promise<void> {
    try {
      await discardTurn(turnId)
    } catch {
      /* the turn is only a cache entry: a failure to delete it must not block the page */
    }
    const askedAbout = { ...state.askedAbout }
    delete askedAbout[turnId]
    write({ lines: state.lines.filter((l) => l.turn?.id !== turnId), askedAbout })
  },
}
