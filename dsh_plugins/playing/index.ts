/** Clip playback and Playlist rendering for dsh. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'
export const name = 'playing'
export const inject = ['tools', 'systemPrompt']
export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['playing'], config)
  ctx.provide('speechPlayingReady', true)
}
