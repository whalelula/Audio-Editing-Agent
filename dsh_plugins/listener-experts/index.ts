/** One standalone listening round for the bound DeepSeek worker. */
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '../session-control/index.ts'

export const name = 'listener-experts'
export const inject = ['tools']
export interface Config { toolName: string }

export function apply(ctx: Context, config: Config): void {
  if (!config.toolName) throw new Error('listener-experts requires toolName')
  ctx.tools.register({
    name: config.toolName,
    timeoutMs: Number(process.env.SPEECH_AGENT_TOOL_TIMEOUT_MS ?? 1800000),
    description: 'Ask MOSS-Audio and Qwen3-Omni to listen to the same audio intervals. Supply sample_id and question. Include the original reference_sample_id for comparisons and all explicit criteria for evaluation or acceptance. Returns observations from MOSS-Audio and an assessment from Qwen. Qwen uses the original MOSS report and the task context. Read qwen.evaluation for verbatim MOSS evidence and qwen.task_reasoning for the implications. If the listeners disagree on an edit position, replay each candidate interval separately with the same neutral question. Keep unresolved timing uncertain. Read review_status and acceptance. If Qwen fails, reviews retains the MOSS evidence and qwen_error identifies the missing assessment.',
    parameters: {
      type: 'object',
      properties: {
        sample_id: { type: 'string', description: 'Audio sample in this worker.' },
        reference_sample_id: { type: 'string', description: 'Original recording to compare. Required when asking how the candidate differs from the original. A descriptive comparison may omit criteria.' },
        start_seconds: { type: 'number', minimum: 0, description: 'Optional start on each recording, in source seconds.' },
        end_seconds: { type: 'number', exclusiveMinimum: 0, description: 'Optional end on each recording, in source seconds.' },
        question: { type: 'string', description: 'The listening question. Put individual acceptance conditions in criteria when requesting judgments.' },
        criteria: { type: 'array', minItems: 1, items: { type: 'string', minLength: 1 }, description: 'Required for evaluation or acceptance: one concrete audible condition per item. Omit only for a description. The MOSS-Audio judgment governs acceptance for these audible conditions.' },
      },
      required: ['sample_id', 'question'],
      additionalProperties: false,
    },
    output: { schema: {}, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(args, exec) {
      const identity = ctx.get('speechSessionBinding')?.capture(exec.agent)
      if (!identity?.call_id) throw new Error('Listening requires a bound worker call')
      const url = process.env.SPEECH_AGENT_URL
      if (!url) throw new Error('SPEECH_AGENT_URL is required')
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      if (process.env.SPEECH_AGENT_TOKEN) headers.Authorization = `Bearer ${process.env.SPEECH_AGENT_TOKEN}`
      const response = await fetch(new URL('/worker/review', url), {
        method: 'POST', headers, signal: exec.signal,
        body: JSON.stringify({ ...args as Record<string, unknown>, phase: 'standalone', ...identity }),
      })
      if (!response.ok) throw new Error(`Listening HTTP ${response.status}: ${await response.text()}`)
      return response.json()
    },
  })
}
