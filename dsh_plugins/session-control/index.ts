/** A private terminal transport over the complete official SessionController. */
import { createInterface } from 'node:readline'
import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { SessionEvent, SessionId } from '@deepseek-ai/dsh-session'
import { ApiSessionNotFound, SessionController } from '@deepseek-ai/dsh-api-session-controller'
import type { SessionRequestId } from '@deepseek-ai/dsh-api-session-controller'
import type {} from '@deepseek-ai/dsh-api-session-controller'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/cordis-plugin-loader'
import type {} from '@deepseek-ai/dsh-cmdline'
import type {} from '@deepseek-ai/dsh-subagent'
import type {} from '@deepseek-ai/dsh-client-file-upload'

export const name = 'speech-session-control'
export const inject = ['sessionPersistence', 'systemPrompt', 'loader', 'sessions', 'agents', 'fileUploads']
export interface AudioIdentity { readonly root_id: string; readonly generation: number; readonly agent_id: string }
export interface AudioBinding {
  capture(agent: Agent | undefined): AudioIdentity | undefined
  permits(agent: Agent | undefined): boolean
}
declare module '@deepseek-ai/cordis' {
  interface Context { speechSessionBinding: AudioBinding }
}
type Request = { id: number; op: string; root_id?: string; generation?: number; task?: string }
const write = (value: object): void => { process.stdout.write(`${JSON.stringify(value)}\n`) }
const message = (error: unknown): string => error instanceof Error ? error.message : String(error)

function summarize(events: readonly SessionEvent[]) {
  let final_response = ''
  let reason: { kind?: string } | undefined
  for (const event of events) {
    if (event.type === 'assistant/message') final_response = event.data.message.content
      .filter(block => block.type === 'text').map(block => block.text).join('')
    if (event.type === 'turn/end') reason = event.data.reason
  }
  return { final_response, reason, returncode: reason?.kind === 'completed' ? 0 : 1 }
}

export function apply(ctx: Context): void {
  // RC2 retains native AgentHandles on this Fiber. Replacing only this child
  // releases writers without unloading the shared transport or tool effects.
  // RC2's traced FileUploads resolver compares a function-valued field by
  // identity during disposal. Keep one public upstream resolver for this
  // runtime, and let each controller own only its closure-based delegate.
  const uploads = ctx.fileUploads
  type Resolver = Parameters<typeof uploads.registerAgentResolver>[0]
  let resolveUpload: Resolver | undefined
  ctx.effect(() => uploads.registerAgentResolver(async id => {
    const resolve = resolveUpload
    if (!resolve) throw new Error('Session controller is unavailable')
    return resolve(id)
  }))
  const controllerContext = ctx.isolate('fileUploads')
  const registerResolver = (resolve: Resolver): (() => void) => {
    if (resolveUpload) throw new Error('Session resolver is already registered')
    resolveUpload = resolve
    return () => { if (resolveUpload === resolve) resolveUpload = undefined }
  }
  controllerContext.plugin(function controllerUploads(scope: Context) {
    // A plain facade prevents Cordis from re-tracing function identity. The
    // official controller uses only these public upload admission methods.
    scope.provide('fileUploads', {
      registerAgentResolver: registerResolver,
      resolve: uploads.resolve.bind(uploads),
      bindPrompt: uploads.bindPrompt.bind(uploads),
      retirePrompt: uploads.retirePrompt.bind(uploads),
    } as typeof uploads)
  })
  let controllerFiber = controllerContext.plugin(SessionController, { nativeOpen: false })
  const controller = () => controllerFiber.ctx.get('sessionController')!
  let generation = 0
  let accepting = false
  const tasks = new Map<SessionId, string>()
  let sessionId: SessionId | undefined
  let agent: Agent | undefined
  const guardedAgents = new WeakSet<Agent>()
  let starting = false
  let active: number | undefined
  let activeDone: Promise<void> | undefined
  let admission: Promise<unknown> | undefined
  let promptAbort: AbortController | undefined
  let closing = false
  const ready = ctx.loader.await()
  const binding: AudioBinding = {
    capture(candidate) {
      if (!accepting || !candidate || !agent || !sessionId) return undefined
      if (candidate !== agent && !ctx.agents.isOwnedBy(candidate.id, agent)) return undefined
      return Object.freeze({ root_id: sessionId, generation, agent_id: candidate.id })
    },
    permits(candidate) { return this.capture(candidate) !== undefined },
  }
  ctx.provide('speechSessionBinding', binding)
  ctx.on('agent/pre-step', ({ agent: candidate }, next) => {
    if (!binding.permits(candidate)) throw new Error('Session is not bound to this audio project')
    return next()
  })
  // Record task changes as native dynamic context. The task-context plugin
  // restores both this task and core rules after pressure/overflow compaction.
  ctx.systemPrompt.context({ name: 'audio:current-task', order: 2200, text: ({ scope }) => {
    if (scope !== agent) return ''
    const identity = binding.capture(scope as Agent)
    const task = identity && tasks.get(identity.root_id as SessionId)
    return task ? 'Current audio task and constraints (the Python project state remains authoritative):\n' + task : ''
  } })
  const respond = (id: number, value: object) => write({ kind: 'response', id, ok: true, ...value })
  const fail = (id: number, error: unknown) => write({ kind: 'response', id, ok: false, error: message(error) })
  const reader = createInterface({ input: process.stdin, crlfDelay: Infinity })
  reader.on('line', line => {
    let request: Request
    try {
      request = JSON.parse(line)
      if (!Number.isSafeInteger(request.id) || typeof request.op !== 'string') throw new Error('invalid control request')
    } catch (error) { write({ kind: 'protocol-error', error: message(error) }); return }
    void dispatch(request).catch(error => fail(request.id, error))
  })
  reader.on('close', () => { if (!closing) void shutdown().catch(error => process.stderr.write(message(error)+'\n')) })

  async function clearQueue(): Promise<void> {
    if (!agent || !sessionId) return
    for (const pending of [...agent.inbox.nextTurn, ...agent.inbox.nextStep]) {
      await controller().updateQueue({ sessionId, itemId: pending.id, action: { kind: 'remove' } })
    }
  }
  async function cancel(): Promise<void> {
    accepting = false
    promptAbort?.abort()
    await admission?.catch(() => {})
    await clearQueue()
    if (agent && sessionId) controller().cancel({ sessionId })
    await activeDone
    await agent?.whenIdle()
    if (agent) await ctx.sessions.flush(agent.session)
  }
  async function shutdown(responseId?: number): Promise<void> {
    closing = true
    await cancel()
    // Include idle native fork children: return only after all writes are durable.
    for (const session of ctx.sessions.list()) await ctx.sessions.flush(session)
    if (responseId !== undefined) respond(responseId, {})
    reader.close()
    process.stdin.pause()
    ctx.get('appExit')?.(0)
  }
  async function dispatch(request: Request): Promise<void> {
    const { id, op } = request
    if (op === 'hello') { await ready; await controllerFiber.await(); respond(id, { ready: true }); return }
    if (closing) throw new Error('conversation is closing')
    if (op === 'shutdown') { await shutdown(id); return }
    if (op === 'release_controller') {
      if (sessionId && (request.root_id !== sessionId || request.generation !== generation)) throw new Error('Stale or missing session binding')
      if (starting) throw new Error('binding is changing')
      starting = true
      try {
        await cancel()
        for (const resident of ctx.agents.list()) {
          for (const pending of [...resident.inbox.nextTurn, ...resident.inbox.nextStep]) {
            await controller().updateQueue({ sessionId: resident.id, itemId: pending.id, action: { kind: 'remove' } })
          }
          controller().cancel({ sessionId: resident.id })
          await resident.whenIdle()
          await ctx.sessions.flush(resident.session)
        }
        await controllerFiber.dispose()
        if (ctx.agents.list().length) throw new Error('Native agents remain after controller disposal')
        agent = undefined; sessionId = undefined; tasks.clear()
        controllerFiber = controllerContext.plugin(SessionController, { nativeOpen: false })
        await controllerFiber.await()
        respond(id, { released: true })
      } finally { starting = false }
      return
    }
    if (op === 'bind') {
      if (starting) throw new Error('binding is changing')
      if (!request.root_id?.trim() || !Number.isSafeInteger(request.generation) || request.generation! <= generation) {
        throw new Error('A root_id and increasing binding generation are required')
      }
      starting = true
      try {
        await ready
        await controllerFiber.await()
        await cancel()
        sessionId = undefined; agent = undefined
        const root = request.root_id as SessionId
        let resumed = true
        try { await controller().inspect(root) } catch (error) {
          if (!(error instanceof ApiSessionNotFound)) throw error
          resumed = false
        }
        await controller().create({ sessionId: root, cwd: process.cwd() })
        const found = await controller().resolveAgent(root)
        if ('error' in found) throw found.error
        agent = found.agent; sessionId = root
        if (!guardedAgents.has(agent)) {
          agent.ctx.tools.guard(({ agent: current }) => {
            const last = current!.session.snapshotEvents().findLast(event => event.type === 'assistant/message')
            if (last && last.data.message.content.filter(block => block.type === 'tool-call').length > 1)
              return 'None of the tool calls in this response ran. Retry with one tool call and wait for its result before sending another.'
          })
          guardedAgents.add(agent)
        }
        await clearQueue()
        controller().cancel({ sessionId })
        await agent.whenIdle()
        await ctx.sessions.flush(agent.session)
        generation = request.generation!
        accepting = true
        respond(id, { session_id: sessionId, generation, resumed })
      } finally { starting = false }
      return
    }
    if (!agent && (op === 'cancel' || op === 'status')) { respond(id, { status: 'idle' }); return }
    if (!agent || !sessionId) throw new Error('conversation has not started')
    if (request.root_id !== sessionId || request.generation !== generation) throw new Error('Stale or missing session binding')
    if (op === 'status') { respond(id, { session_id: sessionId, status: active === undefined ? 'idle' : 'running' }); return }
    if (op === 'cancel') { await cancel(); respond(id, { status: 'idle' }); return }
    if (op === 'fork') {
      if (active !== undefined) throw new Error('cannot fork an active turn')
      if (starting) throw new Error('binding is changing')
      starting = true
      const parent = agent, parentId = sessionId
      try {
        await parent.whenIdle()
        await ctx.sessions.flush(parent.session)
        const child = await controller().fork({ sessionId: parentId })
        const childAgent = ctx.agents.get(child.sessionId)
        if (!childAgent) throw new Error('Native fork did not create a session')
        await childAgent.whenIdle()
        await ctx.sessions.flush(childAgent.session)
        respond(id, { session_id: child.sessionId, parent_session_id: parentId })
      } finally { starting = false }
      return
    }
    if (op !== 'prompt') throw new Error(`unknown operation: ${op}`)
    if (active !== undefined) throw new Error('conversation already has an active turn')
    if (!request.task?.trim()) throw new Error('task is required')
    if (starting) throw new Error('binding is changing')
    active = id
    accepting = true
    tasks.set(sessionId, request.task)
    promptAbort = new AbortController()
    let finish!: () => void
    activeDone = new Promise<void>(resolve => { finish = resolve })
    const firstSeq = agent.session.seq
    const children = new Set<string>()
    const stopStart = ctx.on('subagent/start', info => {
      if (!binding.permits(ctx.agents.get(info.id))) return
      children.add(info.id)
      write({ kind: 'event', id, event: { type: 'subagent/start', role: 'subagent', session_id: info.id, provider: info.provider } })
    })
    const stopEnd = ctx.on('subagent/end', info => {
      if (children.has(info.id)) write({ kind: 'event', id, event: { type: 'subagent/end', role: 'subagent', session_id: info.id, reason: info.stopReason } })
    })
    const stop = ctx.on('session/event', (session, event) => {
      const main = session === agent!.session
      if (!main && !(binding.permits(ctx.agents.get(session.id)) && event.type === 'todo/write')) return
      const value: Record<string, unknown> = { type: event.type, seq: event.seq,
        session_id: session.id, role: main ? 'main' : 'subagent' }
      if (event.type === 'assistant/message') value.text = event.data.message.content.filter(b => b.type === 'text').map(b => b.text).join('')
      if (event.type === 'turn/end') value.reason = event.data.reason
      if (event.type === 'tool/call') { value.name = event.data.name; value.call_id = event.data.callId }
      if (event.type === 'todo/write') value.todos = event.data.todos
      write({ kind: 'event', id, event: value })
    })
    try {
      // Defer admission one microtask so same-chunk cancellation wins before any model work.
      admission = Promise.resolve().then(() => controller().prompt({ sessionId: sessionId!,
        requestId: randomUUID() as SessionRequestId, mode: 'queue',
        content: [{ type: 'text', text: request.task! }] }, promptAbort!.signal))
      try { await admission } catch (error) {
        if (!promptAbort.signal.aborted) throw error
      }
      await agent.whenIdle()
      await ctx.sessions.flush(agent.session)
      const state = await controller().inspect(sessionId)
      respond(id, { session_id: sessionId, ...summarize(state.events.filter(event => event.seq >= firstSeq)) })
    } finally {
      stop(); stopStart(); stopEnd()
      active = undefined; activeDone = undefined; admission = undefined; promptAbort = undefined; finish()
    }
  }
}
