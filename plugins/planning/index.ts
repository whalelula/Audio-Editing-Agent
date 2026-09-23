/** dsh adapter for the planning plugin. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain } from '../bridge.ts'
export const name = 'speech-planning'
export const inject = ['tools']
export async function apply(ctx: Context): Promise<void> {
  await registerDomain(ctx, ['planning'])
  ctx.provide('speechPlanningReady', true)
}
