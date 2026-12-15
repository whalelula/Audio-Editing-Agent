/** One independent official DSH Agent and one private audio workspace per router call. */
import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-agent-preset-registry'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { SessionId } from '@deepseek-ai/dsh-session'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { AudioIdentity } from './index.ts'
import { workerTool } from './qwen.ts'

export interface LoopConfig {
  routerPreset: string
  workerPreset: string
  delegateTool: string
  routerTools: string[]
  workerTools: string[]
  maxSteps: number
  preReview?: boolean
  postReview?: boolean
  preAdjustments?: boolean
  stagedPlanning?: boolean
  passOriginalRequest?: boolean
  requireListenBeforeEdit?: boolean
  readonlyInspectWorker?: boolean
  qwen: { timeoutMs: number }
}
interface Delegation { task: string; input_ids: string[]; transcript_input_ids?: string[]; constraints?: string[]; require_listener?: boolean; acceptance_criteria?: string[] }

interface Report { status: 'success' | 'incomplete' | 'failure'; artifact_ids: string[]; conclusion: string }

const strList = { type: 'array', items: { type: 'string', minLength: 1 }, uniqueItems: true }
const incomplete = (conclusion: string, artifact_ids: string[] = []): Report => ({ status: 'incomplete', artifact_ids, conclusion })
const message = (error: unknown) => error instanceof Error ? error.message : String(error)

async function backend(route: string, data: object, signal: AbortSignal): Promise<Response> {
  const token = process.env.SPEECH_AGENT_TOKEN
  const response = await fetch(new URL('/worker/'+route, process.env.SPEECH_AGENT_URL), {
    method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: 'Bearer '+token } : {}) },
    body: JSON.stringify(data), signal,
  })
  if (!response.ok) throw new Error(`Worker backend ${route} HTTP ${response.status}: ${(await response.text()).slice(0,500)}`)
  return response
}

export interface GroundingState {
  getSourceIds(rootId: SessionId): ReadonlySet<string>
  registerSourceIds(rootId: SessionId, ids: Iterable<string>): void
  getHeardSourceIds(rootId: SessionId): ReadonlySet<string>
  markHeard(rootId: SessionId, ids: Iterable<string>): void
}

const SOURCE_MODIFYING_MODEL_TOOLS = new Set([
  'sam-separation-tool',
  'ACEStep-separate-tool',
  'AuK-edit-tool',
  'StableAudio-edit-tool',
  'ACEStep-edit-tool',
])

const READONLY_INSPECT_TOOLS = new Set([
  'skill',
  'ask_listener_experts',
  'moss_transcribe',
  'run_python',
])

const SAFE_META_TOOLS = new Set([
  'skill',
  'todo_write',
])

const MAX_READONLY_PYTHON_CALLS = 3

export function installDelegation(ctx: Context, config: LoopConfig, workers: Map<string, AudioIdentity>, getOriginalUserRequests?: (rootId: SessionId) => readonly string[], grounding?: GroundingState) {
  if (!Number.isSafeInteger(config.maxSteps) || config.maxSteps < 1) throw new Error('maxSteps must be a positive integer')
  if (config.workerTools.includes(config.delegateTool))
    throw new Error('The delegation tool cannot be a worker capability')
  const staged = config.stagedPlanning !== false
  const delegateDescription = staged
    ? 'Delegate a complete model-assisted audio task to one private DeepSeek worker session. It runs project tools and can request a Listener Expert check before and after an eligible model action. For an audio description, comparison, acceptance check or evaluation, require Listener Expert evidence (MOSS-Audio\'s observations and Qwen\'s assessment). Use require_listener for a text answer about existing audio and acceptance_criteria for new audio that needs acceptance. Other work such as formal transcription, generation or editing can proceed without experts unless it includes one of these checks. Read status, artifact_ids, conclusion and listener_reviews. Incomplete handoffs may include the original candidate WAV for inspection or another listening check. Use each sample\'s acceptance verdict when deciding adoption. For requested transcripts also read the returned MOSS segments alongside any audio-checked corrections in the conclusion. Available project tools in this worker: '+config.workerTools.join(', ')+'.'
    : (config.requireListenBeforeEdit
        ? 'Delegate an audio task to one private DeepSeek worker session. For any unheard source audio, first run a read-only listening delegation with require_listener=true before issuing an editing delegation. It runs project tools in its own workspace and returns status, artifact_ids and conclusion. Available project tools in this worker: '+config.workerTools.join(', ')+'.'
        : 'Delegate an audio task to one private DeepSeek worker session. It runs project tools in its own workspace and returns status, artifact_ids and conclusion. Available project tools in this worker: '+config.workerTools.join(', ')+'.')
  const delegateProperties = staged ? {
      task: { type: 'string', minLength: 1, description: 'Specify the goal, source/reference roles and desired deliverable. Match audio1, audio2 and their IDs using attachment_sample_ids. The user instruction determines each attachment\'s role. For a text evaluation of existing audio, include the audible conditions here.' },
      input_ids: { ...strList, description: 'Exact published sample IDs for all sources and references this worker needs. A fresh delegation has its own workspace.' },
      constraints: { ...strList, description: 'Requirements to preserve, operation order and requested controls.' },
      acceptance_criteria: { ...strList, description: 'Audible acceptance conditions for a new audio deliverable. The Listener Expert must review each final candidate using these exact conditions. Leave empty for a text-only result.' },
      transcript_input_ids: { ...strList, description: 'Subset of input_ids requiring formal MOSS transcription. Omit for a listening description unless a transcript is also needed.' },
      require_listener: { type: 'boolean', description: 'Set true for listening descriptions, comparisons, acceptance checks or evaluations of supplied audio. MOSS-Audio and Qwen3-Omni hear the same audio intervals. Qwen grounds its assessment in the original MOSS report and the task. If listeners disagree on an edit position, require a separate replay of each candidate interval with the same neutral question. Nonempty acceptance_criteria already require this on each new audio deliverable.' },
    } : {
      task: { type: 'string', minLength: 1, description: 'Specify the goal, source/reference roles and desired deliverable. Match audio1, audio2 and their IDs using attachment_sample_ids.' },
      input_ids: { ...strList, description: 'Exact published sample IDs for all sources and references this worker needs. A fresh delegation has its own workspace.' },
      constraints: { ...strList, description: 'Optional requirements or controls to preserve.' },
      ...(config.requireListenBeforeEdit ? {
        require_listener: { type: 'boolean', description: 'Set true for a read-only open-ended listening inspection on an unheard source audio before planning or running edits. Omit or set false for editing delegations.' },
      } : {}),
    }
  ctx.tools.register({
    name: config.delegateTool,
    description: delegateDescription,
    parameters: { type: 'object', properties: delegateProperties, required: ['task', 'input_ids'], additionalProperties: false },
    timeoutMs: Number(process.env.SPEECH_AGENT_TOOL_TIMEOUT_MS ?? 1800000),
    output: { schema: {}, render(_args, value) { return [{ type: 'text', text: JSON.stringify(value) }] } },
    async execute(args, exec) {
      const root = ctx.speechSessionBinding.capture(exec.agent)
      if (!root || root.call_id || root.agent_id !== root.root_id) throw new Error('Only the bound router may delegate')
      const requested = args as Delegation
      const spec = { ...requested, constraints: requested.constraints ?? [],
        acceptance_criteria: requested.acceptance_criteria ?? [] }
      const rootSessionId = root.root_id as SessionId
      const isReadOnlyInspection = spec.acceptance_criteria.length === 0 && (Boolean(spec.require_listener) || Boolean(spec.transcript_input_ids?.length))
      const unheardBeforeOpen = (grounding && spec.input_ids.length > 0)
        ? (() => {
            const sources = grounding.getSourceIds(rootSessionId)
            const heard = grounding.getHeardSourceIds(rootSessionId)
            return spec.input_ids.filter(id => sources.has(id) && !heard.has(id))
          })()
        : []
      const hasUnheardSource = unheardBeforeOpen.length > 0
      if (config.requireListenBeforeEdit && hasUnheardSource && !isReadOnlyInspection) {
        return {
          status: 'failure',
          artifact_ids: [],
          conclusion:
            `Uninspected source sample(s): ${JSON.stringify(unheardBeforeOpen)}. ` +
            `Run a read-only listening delegation first (require_listener=true, empty acceptance_criteria) ` +
            `so the worker completes an open-ended ask_listener_experts call (without criteria, non-incomplete) before issuing an edit delegation.`,
        }
      }
      const sessionId = ('session-'+randomUUID()) as SessionId
      const identity = Object.freeze({ root_id: root.root_id, generation: root.generation, agent_id: sessionId, call_id: exec.callId })
      const open = await backend('open', { ...spec, ...identity }, exec.signal)
      const { input_ids, attachment_sample_ids } = await open.json() as { input_ids: string[]; attachment_sample_ids: Record<string, string> }
      if (grounding && attachment_sample_ids) {
        grounding.registerSourceIds(rootSessionId, Object.values(attachment_sample_ids))
      }
      workers.set(sessionId, identity)
      let delivery: Report | undefined
      let result: Report
      try {
        const { provider, model } = exec.agent!.session.requestHeader()!.config
        const handle = await ctx.agents.create({
          sessionId, agentOptions: { provider, model },
          signal: exec.signal, meta: { cwd: process.cwd(), agentPreset: config.workerPreset },
          setup: async scope => {
            await ctx.agentPresets.mount(scope, config.workerPreset)
            const readonlyMode = Boolean(config.readonlyInspectWorker && isReadOnlyInspection && hasUnheardSource)
            const effectiveWorkerTools = readonlyMode
              ? config.workerTools.filter(name => READONLY_INSPECT_TOOLS.has(name))
              : config.workerTools
            const effectiveMaxSteps = readonlyMode ? Math.min(config.maxSteps, 20) : config.maxSteps
            let currentStep = 0
            let readonlyPythonCalls = 0
            scope.on('agent/pre-step', ({ step }, next) => {
              currentStep = step
              if (step > effectiveMaxSteps) throw new Error(`Worker exhausted its ${effectiveMaxSteps}-step budget`)
              return next()
            })
            scope.tools.guard(({ agent }) => {
              const last = agent!.session.snapshotEvents().findLast(event => event.type === 'assistant/message')
              if (!last) return
              const calls = last.data.message.content.filter(block => block.type === 'tool-call')
              if (calls.length <= 1) return
              const names = calls.map(block => (block as { name?: string }).name ?? '')
              const hasTerminal = names.some(n => n === 'deliver_worker_audio' || n === 'fail_delegation')
              const nonMeta = names.filter(n => !SAFE_META_TOOLS.has(n))
              if (hasTerminal || nonMeta.length > 1)
                return 'None of the tool calls in this response ran. Retry with one action tool call (optionally alongside skill/todo_write) and wait for its result before sending another.'
            })
            const withBudgetHint = <T>(res: T): T => {
              if (readonlyMode) return res
              const remaining = effectiveMaxSteps - currentStep
              if (remaining <= 6 && remaining >= 0 && res && typeof res === 'object' && !Array.isArray(res)) {
                return {
                  ...(res as Record<string, unknown>),
                  _budget_warning: `Step ${currentStep}/${effectiveMaxSteps} (${remaining} step(s) left). Stop further tuning now: run final ask_listener_experts on your best candidate (if not already reviewed) and call deliver_worker_audio immediately.`,
                } as T
              }
              return res
            }
            for (const name of effectiveWorkerTools) {
              if (name === 'skill') continue
              const tool = ctx.tools.get(name)
              if (!tool) throw new Error('Missing configured worker tool: ' + name)
              const wrapped = workerTool(tool, spec, config.workerTools.includes('ask_listener_experts'), async (request, signal) => {
                const response = await backend('review', { ...request, ...identity }, signal)
                return response.json()
              }, config.preReview !== false, config.postReview !== false, config.preAdjustments !== false)
              if (config.requireListenBeforeEdit && grounding && name === 'ask_listener_experts') {
                scope.tools.register({
                  ...wrapped,
                  async execute(envelope, toolExec) {
                    const env = envelope as { arguments?: Record<string, unknown> }
                    const rawArgs = env?.arguments ?? {}
                    const effectiveArgs = readonlyMode && 'criteria' in rawArgs
                      ? Object.fromEntries(Object.entries(rawArgs).filter(([k]) => k !== 'criteria'))
                      : rawArgs
                    const effectiveEnvelope = effectiveArgs === rawArgs ? envelope : { ...env, arguments: effectiveArgs }
                    const hasCriteria = Array.isArray(effectiveArgs.criteria) && effectiveArgs.criteria.length > 0
                    const res = await wrapped.execute(effectiveEnvelope, toolExec)
                    const status = (res as { review_status?: string } | null)?.review_status
                    if (!hasCriteria && res && typeof res === 'object' && status !== 'incomplete') {
                      const heardIds: string[] = []
                      if (typeof effectiveArgs.sample_id === 'string' && effectiveArgs.sample_id) heardIds.push(effectiveArgs.sample_id)
                      if (typeof effectiveArgs.reference_sample_id === 'string' && effectiveArgs.reference_sample_id) heardIds.push(effectiveArgs.reference_sample_id)
                      if (heardIds.length) grounding.markHeard(rootSessionId, heardIds)
                    }
                    return withBudgetHint(res)
                  },
                })
              } else if (config.requireListenBeforeEdit && grounding && SOURCE_MODIFYING_MODEL_TOOLS.has(name)) {
                scope.tools.register({
                  ...wrapped,
                  async execute(envelope, toolExec) {
                    const args = (envelope as { arguments?: Record<string, unknown> })?.arguments ?? {}
                    const sources = grounding.getSourceIds(rootSessionId)
                    const heard = grounding.getHeardSourceIds(rootSessionId)
                    const candidateIds = [args.sample_id, args.reference_sample_id].filter((v): v is string => typeof v === 'string' && Boolean(v))
                    const unheard = candidateIds.filter(id => sources.has(id) && !heard.has(id))
                    if (unheard.length > 0) {
                      throw new Error(`Source sample(s) ${JSON.stringify(unheard)} have not had an open-ended listen yet. Call ask_listener_experts without criteria on the source audio first.`)
                    }
                    return withBudgetHint(await wrapped.execute(envelope, toolExec))
                  },
                })
              } else if (readonlyMode && name === 'run_python') {
                scope.tools.register({
                  ...wrapped,
                  async execute(envelope, toolExec) {
                    readonlyPythonCalls += 1
                    if (readonlyPythonCalls > MAX_READONLY_PYTHON_CALLS) {
                      return {
                        ok: false,
                        limit_reached: true,
                        note: `Read-only inspection allows at most ${MAX_READONLY_PYTHON_CALLS} run_python calls. You already have waveform measurements—complete open-ended ask_listener_experts (if not done) and return your concise listening report now.`,
                      }
                    }
                    return wrapped.execute(envelope, toolExec)
                  },
                })
              } else {
                scope.tools.register({
                  ...wrapped,
                  async execute(envelope, toolExec) {
                    return withBudgetHint(await wrapped.execute(envelope, toolExec))
                  },
                })
              }
            }
            if (!readonlyMode) scope.tools.register(defineTool({
              name: 'deliver_worker_audio',
              description: 'End this delegation by returning the selected new audio samples and a summary to the router. Include the evidence and any missing assessment. Returning a candidate for listening does not certify acceptance. Call alone.',
              parameters: {
                sample_ids: { type: 'array', items: { type: 'string' }, required: true },
                summary: { type: 'string', required: true },
              },
              output: { schema: { type: 'string' }, render: (_args, text) => [{ type: 'text', text }] },
              async execute({ sample_ids, summary }, exec) {
                if (!sample_ids.length || !summary.trim()) throw new Error('Audio delivery requires sample IDs and a summary')
                delivery = { status: 'success', artifact_ids: sample_ids, conclusion: summary }
                exec.concludeTurn()
                return summary
              },
            }))
            scope.tools.register(defineTool({
              name: 'fail_delegation',
              description: 'End this delegation with a specific reason when work is incomplete. Include sample_ids for the actual intended candidates already produced so the router can inspect the same WAV. Omit sample_ids if none was selected. Call alone.',
              parameters: { reason: { type: 'string', required: true }, sample_ids: { type: 'array', items: { type: 'string' } } },
              output: { schema: { type: 'string' }, render: (_args, text) => [{ type: 'text', text }] },
              async execute({ reason, sample_ids }, exec) {
                if (!reason.trim()) throw new Error('A failure reason is required')
                delivery = incomplete(reason, sample_ids)
                exec.concludeTurn()
                return reason
              },
            }))
            // The native skill reader keeps its own schema and resolves this worker's preset.
            scope.tools.restrict({ allow: effectiveWorkerTools.filter(name => name === 'skill') })
          },
        })
        const agent = handle.agent
        const cancel = () => agent.cancel({ kind: 'parent' })
        exec.signal.addEventListener('abort', cancel, { once: true })
        try {
          exec.signal.throwIfAborted()
          const originalRequests = config.passOriginalRequest
            ? (getOriginalUserRequests?.(root.root_id as SessionId) ?? [])
            : []
          const currentOriginal = originalRequests.length ? originalRequests[originalRequests.length - 1] : undefined
          const priorOriginals = originalRequests.length > 1 ? originalRequests.slice(0, -1) : []
          const brief = [
            ...(currentOriginal
              ? [
                  'original_user_request (read-only, verbatim from user; authoritative over router assumptions if audio evidence conflicts): ' + JSON.stringify(currentOriginal),
                  ...(priorOriginals.length ? ['prior_user_requests (read-only, earlier turns in chronological order): ' + JSON.stringify(priorOriginals)] : []),
                  'router_brief:\n' + spec.task,
                ]
              : [spec.task]),
            'input_ids: '+JSON.stringify(input_ids),
            'attachment_sample_ids (user attachment labels): '+JSON.stringify(attachment_sample_ids),
            ...(spec.constraints.length ? ['Constraints: '+JSON.stringify(spec.constraints)] : []),
            ...(spec.acceptance_criteria.length ? ['acceptance_criteria: '+JSON.stringify(spec.acceptance_criteria)] : []),
            ...(spec.require_listener ? ['require_listener: true'] : []),
            ...(spec.transcript_input_ids?.length ? ['transcript_input_ids: '+JSON.stringify(spec.transcript_input_ids)] : []),
          ].join('\n\n')
          agent.followup(createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: brief }] }))
          await agent.whenIdle()
          await ctx.sessions.flush(agent.session)
          const events = agent.session.snapshotEvents()
          const finalMessage = events.findLast(e => e.type === 'assistant/message')
          const finalText = finalMessage?.data.message.content.filter(b => b.type === 'text').map(b => b.text).join('')
          const end = events.findLast(e => e.type === 'turn/end')
          if (end?.data.reason.kind !== 'completed') {
            const reason = end?.data.reason
            result = incomplete(reason?.kind === 'error' ? reason.error.message :
              'Worker ended without completing ('+(reason?.kind ?? 'no turn')+')', delivery?.artifact_ids)
          } else if (delivery) {
            result = delivery
          } else if (finalText?.trim()) {
            result = { status: 'success', artifact_ids: [], conclusion: finalText }
          } else {
            result = incomplete('Worker completed without an answer')
          }
        } finally {
          exec.signal.removeEventListener('abort', cancel)
          await handle.dispose()
        }
      } catch (error) {
        result = incomplete('Worker execution failed: '+message(error), delivery?.artifact_ids)
      } finally {
        workers.delete(sessionId)
      }
      if (exec.signal.aborted) result = { status: 'failure', artifact_ids: [], conclusion: 'Router cancelled the delegation' }
      const close = (report: Report) => backend('close', { ...identity, ...report }, AbortSignal.timeout(config.qwen.timeoutMs))
      let closed: Response
      try { closed = await close(result) }
      catch (error) {
        if (result.status !== 'success') throw error
        closed = await close(incomplete('Worker result could not be accepted: '+message(error)+'\nWorker summary: '+result.conclusion, result.artifact_ids))
      }
      return closed.json()
    },
  })
  const decorated = new WeakSet<Agent>()
  return (router: Agent) => {
    if (decorated.has(router)) return
    router.ctx.tools.restrict({ allow: config.routerTools })
    decorated.add(router)
  }
}
