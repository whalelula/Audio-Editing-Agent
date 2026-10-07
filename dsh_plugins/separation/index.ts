/** dsh adapter for SAM-based separation. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'
export const name = 'separation'
export const inject = ['tools', 'systemPrompt']
export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['separation'], config)
  ctx.provide('speechSeparationReady', true)
}
