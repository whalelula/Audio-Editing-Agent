/** dsh adapter for the editing plugin. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain } from '../bridge.ts'
export const name = 'editing'
export const inject = ['tools']
export async function apply(ctx: Context): Promise<void> {
  await registerDomain(ctx, ['editing'])
  ctx.provide('speechEditingReady', true)
}
