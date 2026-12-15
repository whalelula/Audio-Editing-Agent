/** Worker-scoped envelope for a single model action and its optional Listener Expert rounds. */
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'

type Args = Record<string, unknown>
type Adjustment = { choices: string[] } | { minimum: number; maximum: number }
interface Perception {
  intent: string
  criteria?: string[]
  start_seconds?: number
  end_seconds?: number
  adjustments?: Record<string, Adjustment>
}
interface Assignment { task: string; constraints: string[]; acceptance_criteria: string[] }
interface Opinion {
  review_status: 'complete' | 'degraded' | 'incomplete'
  qwen: { decision: 'allow' | 'adjust' | 'reject'; changes: Args; reason: string } | null
  moss_error?: string
  qwen_error?: string
}
type Review = (request: Args, signal: AbortSignal) => Promise<Opinion>

const adjustableFields: Record<string, string[]> = {
  'ACEStep-separate-tool': ['instruction'],
  'AuK-edit-tool': ['instruction', 'target_duration'],
  'AuK-generate-tool': ['instruction', 'target_duration'],
  'StableAudio-edit-tool': ['instruction', 'strength', 'target_duration'],
  'ACEStep-edit-tool': ['instruction', 'strength', 'start', 'end'],
  'ACEStep-generate-tool': ['instruction', 'target_duration', 'bpm'],
}

type Field = { type: string; minimum?: number; exclusiveMinimum?: number; maximum?: number }
const valueSchema = (field: Field) => Object.fromEntries(Object.entries(field).filter(
  ([name]) => ['type', 'minimum', 'exclusiveMinimum', 'maximum'].includes(name)))

function perceptionSchema(fields: Record<string, Field>, preAdjustments: boolean = true, preReview: boolean = true) {
  const adjustments = Object.fromEntries(Object.entries(fields).map(([name, field]) => [name,
    field.type === 'string' ? { type: 'object', additionalProperties: false, required: ['choices'], properties: {
      choices: { type: 'array', minItems: 1, uniqueItems: true, items: { type: 'string', minLength: 1 },
        description: 'Exact complete alternative strings for the same target, preauthorized by DeepSeek.' },
    } } : { type: 'object', additionalProperties: false, required: ['minimum', 'maximum'],
      properties: { minimum: valueSchema(field), maximum: valueSchema(field) } },
  ]))
  const baseProperties = {
    intent: { type: 'string', minLength: 1, description: 'Identify the same audible target, constraints, and the decision to make.' },
    start_seconds: { type: 'number', minimum: 0, description: 'Listening excerpt start on each recording; does not crop the model action.' },
    end_seconds: { type: 'number', exclusiveMinimum: 0, description: 'Listening excerpt end on each recording, in source seconds.' },
    criteria: { type: 'array', items: { type: 'string', minLength: 1 },
      description: 'Additional audible acceptance conditions for this candidate.' },
  }
  const allowAdjust = preReview && preAdjustments
  return {
    type: 'object', additionalProperties: false, required: ['intent'],
    description: !preReview
      ? 'Optional post-review after execution (no pre-review gate; never blocks or modifies tool arguments). After the model runs, the Listener Expert compares the generated candidate against the source/reference audio and returns factual auditory feedback and natural-language revision suggestions. Omit to execute without automatic post-review. Requires source/reference audio.'
      : allowAdjust
      ? 'Optional pre- and post-review. MOSS-Audio and Qwen3-Omni hear the same audio intervals. Qwen grounds its action or assessment in the original MOSS report and task. If the listeners disagree on an edit position, replay each candidate interval separately with the same neutral question. Omit for direct execution. Requires source/reference audio.'
      : 'Optional pre- and post-review. The Listener Expert hears the audio before and/or after execution. Pre-review only returns allow or reject with auditory observations and natural-language suggestions (never modifies arguments); if rejected, revise parameters yourself and retry. Post-review assesses the candidate against criteria with natural-language feedback only. Omit for direct execution. Requires source/reference audio.',
    properties: allowAdjust
      ? {
          ...baseProperties,
          adjustments: { type: 'object', additionalProperties: false, properties: adjustments,
            description: 'Only these explicitly authorized adjustments are possible. Omit to permit only allow or reject.' },
        }
      : baseProperties,
  }
}

function revisedArgs(args: Args, proposed: Args, permissions: Record<string, Adjustment>, fields: Record<string, Field>) {
  for (const [name, value] of Object.entries(proposed)) {
    if (!Object.hasOwn(fields, name) || !Object.hasOwn(permissions, name))
      throw new Error('Unauthorized change to ' + name)
    const permission = permissions[name]
    const field = fields[name]
    if (field.type === 'string' && 'choices' in permission && Array.isArray(permission.choices) &&
        typeof value === 'string' && value.trim() && permission.choices.includes(value))
      continue
    if ('minimum' in permission && typeof permission.minimum === 'number' && typeof permission.maximum === 'number' &&
        typeof value === 'number' && Number.isFinite(value) &&
        value >= permission.minimum && value <= permission.maximum &&
        (field.type === 'number' || (field.type === 'integer' && Number.isInteger(value))) &&
        (field.minimum === undefined || value >= field.minimum) &&
        (field.maximum === undefined || value <= field.maximum) &&
        (field.exclusiveMinimum === undefined || value > field.exclusiveMinimum))
      continue
    throw new Error('Proposed value is outside the authorized values for ' + name)
  }
  return { ...args, ...proposed }
}

export function workerTool(tool: ToolDefinition, assignment: Assignment, listenerEnabled: boolean, review: Review, preReview: boolean = true, postReview: boolean = true, preAdjustments: boolean = true): ToolDefinition {
  const allowed = listenerEnabled && (preReview || postReview) ? adjustableFields[tool.name] : undefined
  const properties = (tool.parameters as { properties: Record<string, Field> }).properties
  const fields = Object.fromEntries((allowed ?? []).map(name => [name, properties[name]]))
  const timeoutMs = tool.timeoutMs ?? 1800000
  return {
    name: tool.name, description: tool.description,
    parameters: { type: 'object', additionalProperties: false, required: ['arguments'],
      properties: { arguments: tool.parameters, ...(allowed ? { perception: perceptionSchema(fields, preAdjustments, preReview) } : {}) } },
    timeoutMs: allowed ? 3 * timeoutMs : timeoutMs,
    output: { schema: {}, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(envelope, exec) {
      const { arguments: args, perception } = envelope as { arguments: Args; perception?: Perception }
      if (!perception) return tool.execute(args, exec)
      if (!allowed) throw new Error('This tool does not support expert action review')
      const source = args.sample_id ?? args.reference_sample_id
      const initial = { tool: tool.name, original_arguments: args }
      if (typeof source !== 'string' || !source)
        return { ...initial, status: 'pre_failed', reason: 'No source/reference audio for pre-review. Generate directly and review the output separately.' }
      const adjustments = preAdjustments ? (perception.adjustments ?? {}) : {}
      const criteria = [...new Set([...assignment.acceptance_criteria, ...(perception.criteria ?? [])])]
      const action = preAdjustments
        ? { ...initial, goal: assignment.task, constraints: assignment.constraints, adjustments }
        : { ...initial, goal: assignment.task, constraints: assignment.constraints }
      const listening = { question: perception.intent, criteria, start_seconds: perception.start_seconds, end_seconds: perception.end_seconds }
      const reference = args.reference_sample_id !== source ? args.reference_sample_id : undefined
      let pre: Opinion | undefined
      let finalArgs: Args = args
      if (preReview) {
        try {
          pre = await review({ phase: 'pre', sample_id: source, reference_sample_id: reference, ...listening, action }, exec.signal)
        } catch (error) {
          exec.signal.throwIfAborted()
          return { ...initial, status: 'pre_failed', reason: error instanceof Error ? error.message : String(error) }
        }
        if (!pre.qwen || pre.review_status === 'incomplete')
          return { ...initial, listener: { pre }, status: 'pre_failed', reason: pre.moss_error ?? pre.qwen_error ?? 'The expert pre-check is incomplete.' }
        const { decision, changes, reason } = pre.qwen
        if (decision === 'reject') return { ...initial, listener: { pre }, status: 'rejected', reason }
        if (!preAdjustments) {
          if (decision !== 'allow' || (changes && Object.keys(changes).length > 0)) {
            return { ...initial, listener: { pre }, status: 'rejected', reason: reason || 'Parameter adjustments are disabled; revise arguments in DeepSeek and retry.' }
          }
          finalArgs = args
        } else {
          try {
            finalArgs = revisedArgs(args, changes, adjustments, fields)
          } catch (error) {
            return { ...initial, listener: { pre }, status: 'rejected', reason: error instanceof Error ? error.message : String(error) }
          }
        }
      }
      const listener = pre ? { pre } : {}
      const execution = { ...initial, final_arguments: finalArgs }
      let result
      try {
        result = await tool.execute(finalArgs, exec)
      } catch (error) {
        exec.signal.throwIfAborted()
        return { ...execution, listener, status: 'tool_failed', reason: error instanceof Error ? error.message : String(error) }
      }
      if (!postReview) {
        return { ...execution, tool_result: result, status: 'executed', listener }
      }
      try {
        const candidate = (result as Args).sample_id
        if (typeof candidate !== 'string' || !candidate) throw new Error('Selected candidate missing from tool result')
        const post = await review({ phase: 'post', sample_id: candidate, reference_sample_id: source, ...listening,
          action: { ...action, final_arguments: finalArgs, tool_result: result } }, exec.signal)
        return { ...execution, tool_result: result, status: 'executed', listener: pre ? { pre, post } : { post } }
      } catch (error) {
        exec.signal.throwIfAborted()
        return { ...execution, tool_result: result, listener, status: 'post_failed', reason: error instanceof Error ? error.message : String(error) }
      }
    },
  }
}
