/** Speaker-attributed speech transcription of one worker project source. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    mossTranscribeReady: true
  }
}

export const name = 'moss-transcribe'
export const inject = ['tools', 'systemPrompt']

export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, [name], config)
  ctx.provide('mossTranscribeReady', true)
}
