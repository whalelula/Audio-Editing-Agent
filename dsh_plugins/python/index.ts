/** Run a DeepSeek-authored script against the bound audio project. */
import type { Context } from '@deepseek-ai/cordis'
import { registerDomain, type DomainConfig } from '../bridge.ts'

export const name = 'project-python'
export const inject = ['tools', 'systemPrompt']

export async function apply(ctx: Context, config: DomainConfig): Promise<void> {
  await registerDomain(ctx, ['python'], config)
  ctx.provide('speechPythonReady', true)
}
