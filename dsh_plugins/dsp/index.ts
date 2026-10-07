/** Materialize deterministic DSP as immutable audio assets. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'
export const name = 'dsp'
export const inject = ['tools', 'systemPrompt']
export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['dsp'], config)
  ctx.provide('speechDspReady', true)
}
