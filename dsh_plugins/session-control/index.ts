/** A private terminal transport over the complete official SessionController. */
import { createInterface } from 'node:readline'
import { installDelegation, type LoopConfig } from './delegation.ts'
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
import type {} from '@deepseek-ai/dsh-client-file-upload'

export const name = 'speech-session-control'
export const inject = ['sessionPersistence', 'systemPrompt', 'loader', 'sessions', 'agents', 'fileUploads']
export interface AudioIdentity { readonly root_id: string; readonly generation: number; readonly agent_id: string; readonly call_id?: string }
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

export function apply(ctx: Context, config: { loop: LoopConfig }): void {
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
  type Binding = {
    sessionId: SessionId; agent: Agent; generation: number; accepting: boolean
    active?: number; activeDone?: Promise<void>; admission?: Promise<unknown>; promptAbort?: AbortController
  }
  const bindings = new Map<SessionId, Binding>()
  const workers = new Map<string, AudioIdentity>()
  const decorateRouter = installDelegation(ctx, config.loop, workers)
  const tasks = new Map<SessionId, string>()
  let starting = false
  const changing = new Set<SessionId>()
  let closing = false
  const ready = ctx.loader.await()
  const binding: AudioBinding = {
    capture(candidate) {
      if (!candidate) return undefined
      const worker = workers.get(candidate.id)
      if (worker) {
        const root = bindings.get(worker.root_id as SessionId)
        return root?.accepting && root.generation === worker.generation ? worker : undefined
      }
      for (const root of bindings.values()) {
        if (root.accepting && root.agent === candidate) return Object.freeze({
          root_id: root.sessionId, generation: root.generation, agent_id: candidate.id })
      }
      return undefined
    },
    permits(candidate) { return this.capture(candidate) !== undefined },
  }
  ctx.provide('speechSessionBinding', binding)
  ctx.on('agent/pre-step', ({ agent: candidate }, next) => {
    if (!binding.permits(candidate)) throw new Error('Session is not bound to this audio project')
    return next()
  })
  ctx.systemPrompt.context({ name: 'audio:current-task', order: 2200, text: ({ scope }) => {
    const identity = binding.capture(scope as Agent)
    if (!identity || scope !== bindings.get(identity.root_id as SessionId)?.agent) return ''
    const task = tasks.get(identity.root_id as SessionId)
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

  async function clearQueue(root: Binding): Promise<void> {
    for (const pending of [...root.agent.inbox.nextTurn, ...root.agent.inbox.nextStep]) {
      await controller().updateQueue({ sessionId: root.sessionId, itemId: pending.id, action: { kind: 'remove' } })
    }
  }
  async function cancel(root: Binding): Promise<void> {
    root.accepting = false
    root.promptAbort?.abort()
    await root.admission?.catch(() => {})
    await clearQueue(root)
    controller().cancel({ sessionId: root.sessionId })
    await root.activeDone
    await root.agent.whenIdle()
    await ctx.sessions.flush(root.agent.session)
  }
  async function shutdown(responseId?: number): Promise<void> {
    closing = true
    await Promise.all([...bindings.values()].map(cancel))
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
      if (starting) throw new Error('binding is changing')
      starting = true
      for (const id of bindings.keys()) changing.add(id)
      try {
        await Promise.all([...bindings.values()].map(cancel))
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
        bindings.clear(); tasks.clear()
        controllerFiber = controllerContext.plugin(SessionController, { nativeOpen: false })
        await controllerFiber.await()
        respond(id, { released: true })
      } finally { starting = false; changing.clear() }
      return
    }
    if (op === 'bind') {
      if (starting) throw new Error('binding is changing')
      const previous = bindings.get(request.root_id as SessionId)
      if (!request.root_id?.trim() || !Number.isSafeInteger(request.generation) ||
          request.generation! <= (previous?.generation ?? 0)) {
        throw new Error('A root_id and increasing binding generation are required')
      }
      starting = true
      changing.add(request.root_id as SessionId)
      try {
        await ready
        await controllerFiber.await()
        if (previous) await cancel(previous)
        const sessionId = request.root_id as SessionId
        let resumed = true
        try { await controller().inspect(sessionId) } catch (error) {
          if (!(error instanceof ApiSessionNotFound)) throw error
          resumed = false
        }
        const created = await controller().create({ sessionId, cwd: process.cwd(), agentPreset: config.loop.routerPreset })
        if (created.agentPreset !== config.loop.routerPreset) throw new Error('Router preset was not mounted')
        const found = await controller().resolveAgent(sessionId)
        if ('error' in found) throw found.error
        decorateRouter(found.agent)
        const root: Binding = { sessionId, agent: found.agent, generation: request.generation!, accepting: false }
        bindings.set(sessionId, root)
        await clearQueue(root)
        controller().cancel({ sessionId })
        await root.agent.whenIdle()
        await ctx.sessions.flush(root.agent.session)
        root.accepting = true
        respond(id, { session_id: sessionId, generation: root.generation, resumed })
      } finally { starting = false; changing.delete(request.root_id as SessionId) }
      return
    }
    const root = bindings.get(request.root_id as SessionId)
    if (!root && (op === 'cancel' || op === 'status')) { respond(id, { status: 'idle' }); return }
    if (!root) throw new Error('Stale or missing session binding')
    if (request.generation !== root.generation) throw new Error('Stale or missing session binding')
    const { agent, sessionId } = root
    if (op === 'status') { respond(id, { session_id: sessionId, status: root.active === undefined ? 'idle' : 'running' }); return }
    if (op === 'cancel') { await cancel(root); respond(id, { status: 'idle' }); return }
    if (op === 'fork') {
      if (root.active !== undefined) throw new Error('cannot fork an active turn')
      if (starting) throw new Error('binding is changing')
      starting = true
      changing.add(sessionId)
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
      } finally { starting = false; changing.delete(sessionId) }
      return
    }
    if (op !== 'prompt') throw new Error(`unknown operation: ${op}`)
    if (root.active !== undefined) throw new Error('conversation already has an active turn')
    if (!request.task?.trim()) throw new Error('task is required')
    if (changing.has(sessionId)) throw new Error('binding is changing')
    root.active = id
    root.accepting = true
    tasks.set(sessionId, request.task)
    root.promptAbort = new AbortController()
    let finish!: () => void
    root.activeDone = new Promise<void>(resolve => { finish = resolve })
    const firstSeq = agent.session.seq
    const stop = ctx.on('session/event', (session, event) => {
      if (session !== agent.session) return
      const value: Record<string, unknown> = { type: event.type, seq: event.seq,
        session_id: session.id, role: 'main' }
      if (event.type === 'assistant/message') value.text = event.data.message.content.filter(b => b.type === 'text').map(b => b.text).join('')
      if (event.type === 'turn/end') value.reason = event.data.reason
      if (event.type === 'tool/call') { value.name = event.data.name; value.call_id = event.data.callId }
      if (event.type === 'todo/write') value.todos = event.data.todos
      write({ kind: 'event', id, event: value })
    })
    try {
      // Defer admission one microtask so same-chunk cancellation wins before any model work.
      root.admission = Promise.resolve().then(() => controller().prompt({ sessionId: sessionId!,
        requestId: randomUUID() as SessionRequestId, mode: 'queue',
        content: [{ type: 'text', text: request.task! }] }, root.promptAbort!.signal))
      try { await root.admission } catch (error) {
        if (!root.promptAbort.signal.aborted) throw error
      }
      await agent.whenIdle()
      await ctx.sessions.flush(agent.session)
      const state = await controller().inspect(sessionId)
      respond(id, { session_id: sessionId, ...summarize(state.events.filter(event => event.seq >= firstSeq)) })
    } finally {
      stop()
      root.active = undefined; root.activeDone = undefined; root.admission = undefined; root.promptAbort = undefined; finish()
    }
  }
}
