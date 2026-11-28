/** Validate the configured core skill through the official skills service. */
import type { Context } from '@deepseek-ai/cordis'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { renderSkillContent, type SkillDefinition } from '@deepseek-ai/dsh-skill'
import type { Session } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-compaction'
import type {} from '@deepseek-ai/dsh-tool-todo'

export const name = 'audio-task-context'
export const inject = ['agents', 'skills']
export interface Config { coreSkill: Record<string, string> }

declare module '@deepseek-ai/cordis' {
  interface Context { speechTaskContextReady: true }
}

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'audio-task-constraints': { readonly kind: 'audio-task-constraints' }
  }
}

export function apply(ctx: Context, config: Config): void {
  if (!config.coreSkill) throw new Error('A configured core skill is required')
  const tasks = new WeakMap<Session, string>()
  const coreSkills = new WeakMap<Session, SkillDefinition>()
  const compacted = new WeakSet<Session>()
  ctx.on('session/event', (session, event) => {
    if (event.type === 'compaction/summary' || event.type === 'compaction/prune') compacted.add(session)
  })
  const restore = (session: Session): void => {
    if (!compacted.has(session)) return
    const skill = coreSkills.get(session)
    if (!skill) return
    const task = tasks.get(session)
    const messages = [
      ...(task ? [createUserMessage({
        content: [{ type: 'text', text: 'Current audio task and constraints (Python project state is authoritative):\n' + task }],
        source: { kind: 'audio-task-constraints' },
      })] : []),
      createUserMessage({ content: [{ type: 'text', text: renderSkillContent(skill) }],
        source: { kind: 'skill-invocation', name: skill.name, form: 'instructions' } }),
    ]
    // Producer-owned restoration is durable context, not fresh inbox work.
    // Keeping decision.messages unchanged preserves the loop's terminal check.
    for (const message of messages) session.append('user/message', message, { surfaceOp: 'append' })
    compacted.delete(session)
  }
  ctx.on('agent/pre-step', async ({ agent, messages, signal }, next) => {
    const userInput = messages.filter(message => message.source.kind === 'user')
    if (userInput.length) tasks.set(agent.session, userInput.flatMap(message => message.content)
      .filter(block => block.type === 'text').map(block => block.text).join('\n'))
    const preset = agent.session.header.agentPreset
    const name = preset && config.coreSkill[preset]
    if (!name) throw new Error(`No core skill for this session preset: ${preset}`)
    const skill = await ctx.skills.get(name, {
      cwd: agent.session.header.cwd, scope: agent, signal,
    })
    if (!skill || !skill.invocation.userInvocable) {
      throw new Error(`Core skill ${name} is missing, unreadable or not user-invocable`)
    }
    coreSkills.set(agent.session, skill)
    // Compaction runs inside next(). Restoring only in systemPrompt.context is
    // too early: the official loop already projected that snapshot before hooks.
    const decision = await next()
    if (decision.kind === 'reject') return decision
    signal.throwIfAborted()
    restore(agent.session)
    return decision
  })
  // Overflow compaction retries the current request without another pre-step.
  // This wrapper is registered before compaction and restores after its retry
  // decision, using the same public Session producer API as pressure recovery.
  ctx.on('agent/request-error', async ({ agent, signal }, next) => {
    const action = await next()
    if (action?.kind === 'retry' && !signal.aborted) restore(agent.session)
    return action
  })
  ctx.provide('speechTaskContextReady', true)
}
