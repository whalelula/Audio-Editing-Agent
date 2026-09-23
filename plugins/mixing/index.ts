/** dsh adapter for the mixing plugin. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain } from '../bridge.ts'
export const name = 'speech-mixing'
export const inject = ['tools']
export async function apply(ctx: Context): Promise<void> {
  await registerDomain(ctx, ['mixing'])
  ctx.provide('speechMixingReady', true)
}
