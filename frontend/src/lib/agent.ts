import { errorText, getJSON, postJSON } from './api'

/**
 * Client for /api/agent: the chat that edits the project, and the covers drawn beside it.
 *
 * Every answer that changed the project carries `ops` (one row per tool call), `after` (the project it produced) and
 * `verification` (the editor's own check plus the diff that proves what really moved). Nothing is saved until
 * `applyTurn` writes it as a normal draft, so a turn can be thrown away without touching the open project.
 */

export interface AgentOp {
  tool: string
  ok: boolean
  summary?: string
  error?: string
  /** The call's arguments as the model sent them (`code` included for run_code). */
  arguments?: Record<string, unknown>
}

export interface AgentIssue {
  level: 'error' | 'warning'
  code: string
  message: string
}

export interface AgentDiff {
  changed: string[]
  not_applied: string[]
  unexpected: string[]
}

export interface AgentVerification {
  shape: { ok: boolean; issues: AgentIssue[]; errors: number; warnings: number }
  diff: AgentDiff
}

export interface AgentTurn {
  id: string
  created: number
  message: string
  reply: string
  ops: AgentOp[]
  after: Record<string, unknown>
  verification: AgentVerification
  model: string
  seconds: number
  applied_draft: string | null
}

export interface AgentHealth {
  can_connect_inkling?: boolean
  route: { ok: boolean; kind?: string; model?: string; label?: string; message?: string; supports_vision?: boolean | null }
  probe: { ok: boolean; has_model: boolean; models: string[]; ms?: number; message?: string }
}

export interface CoverPlan {
  headline: string
  kicker: string
  accent: 'anar' | 'ink'
}

export interface Cover {
  id: string
  headline: string
  kicker: string
  accent: 'anar' | 'ink'
  path: string
  url: string
  width: number
  height: number
}

export interface SiteState {
  site: string
  signed_in: boolean
}

/** Is the agent model reachable, and is the `agent` task routed to it? */
export const connectInkling = () => postJSON('/api/agent/route/init', {})

export const agentHealth = () => getJSON<AgentHealth>('/api/agent/health')

export interface ChatRequest {
  project: Record<string, unknown>
  duration: number
  video_path?: string | null
  message: string
  history?: { role: 'user' | 'assistant'; content: string }[]
  with_frame?: boolean
}

/** One editing turn, with optional live progress. The HTTP response carries the saved turn. */
export async function chatAgent(body: ChatRequest, signal?: AbortSignal, onStage?: (stage: string) => void): Promise<AgentTurn> {
  const taskId = onStage ? `task_agent_${Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8, '0')).join('')}` : undefined
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const ws = taskId ? new WebSocket(`${proto}//${window.location.host}/ws/progress/${taskId}`) : undefined
  if (ws) ws.onmessage = ({ data }) => {
    try {
      const stage = JSON.parse(data).stage
      if (typeof stage === 'string') onStage?.(stage)
    } catch { /* The HTTP result still works if progress is unavailable. */ }
  }

  try {
    const res = await fetch('/api/agent/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...body, task_id: taskId }),
      signal,
    })
    const data = await res.json().catch(() => ({}))
    if (!res.ok) throw new Error(errorText(data, res.statusText))
    return data as AgentTurn
  } finally {
    ws?.close()
  }
}

/** The turn a browser reload would otherwise forget (the answer is saved on the server). */
export const getTurn = (id: string) => getJSON<AgentTurn & { after: Record<string, unknown> }>(`/api/agent/turns/${id}`)

/** Save the turn's project as a draft (the same kind the Drafts panel makes) and return its id. */
export const applyTurn = (id: string) => postJSON<{ draft_id: string; name: string }>(`/api/agent/turn/${id}/apply`, {})

/** Throw the turn's saved file away; the open project was never touched. */
export const discardTurn = (id: string) => postJSON<{ ok: boolean }>(`/api/agent/turn/${id}/discard`, {})

/** Candidate cover headlines for a one-line brief (empty when no model answers). */
export const planCover = (brief: string, count = 3) => postJSON<{ brief: string; plans: CoverPlan[] }>('/api/agent/cover/plan', { brief, count })

/** Draw a 1600x1000 cover and get back a URL the page can show. */
export const makeCover = (plan: { headline: string; kicker: string; accent?: string }) =>
  postJSON<Cover>('/api/agent/cover', plan)

export const siteState = () => getJSON<SiteState>('/api/agent/site')

/** Ask the website to email a sign-in code. */
export const siteCode = (email: string) => postJSON<{ ok: boolean }>('/api/agent/site/code', { email })

/** Check the code from the mail; the session is kept on the server for the uploads that follow. */
export const siteVerify = (email: string, code: string) => postJSON<{ ok: boolean; signed_in: boolean }>('/api/agent/site/verify', { email, code })

export const siteSignOut = () => postJSON<{ ok: boolean; signed_in: boolean }>('/api/agent/site/signout', {})

/** Publish a drawn cover to the website's media library; the reply carries the media id. */
export const uploadCover = (coverId: string, name?: string) =>
  postJSON<{ ok: boolean; cover_id: string; site: string; media: { id: string; url?: string } }>(`/api/agent/cover/${coverId}/upload`, { name })
