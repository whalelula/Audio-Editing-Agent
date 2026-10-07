/** On-demand audio understanding; provider selection belongs to Python config. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'
export const name = 'omni-lens'
export const inject = ['tools', 'systemPrompt']
export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['omni-lens'], config)
  ctx.provide('omniLensReady', true)
}
