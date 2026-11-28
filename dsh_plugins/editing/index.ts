/** dsh adapter for the editing plugin. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'
export const name = 'editing'
export const inject = ['tools', 'systemPrompt']
export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['editing'], config)
  ctx.provide('speechEditingReady', true)
}
