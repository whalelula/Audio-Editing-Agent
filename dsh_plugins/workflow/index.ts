/** Explicit task completion, independent of audio playback and perception. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'
export const name = 'workflow'
export const inject = ['tools', 'systemPrompt']
export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['workflow'], config)
  ctx.provide('speechWorkflowReady', true)
}
