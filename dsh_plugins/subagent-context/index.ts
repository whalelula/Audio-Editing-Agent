/** Wait for native foreground delegation tools before starting a root agent. */
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-subagent'

export const name = 'speech-subagent-context'
export const inject = ['tools', 'subagents']

declare module '@deepseek-ai/cordis' {
  interface Context { speechSubagentsReady: true }
}

export function apply(ctx: Context): void {
  let ready = false
  const check = () => {
    if (!ready && ctx.subagents.getProvider('spawn') && ctx.subagents.getProvider('fork')
        && ctx.tools.get('subagent') && ctx.tools.get('subagent_fork')) {
      ready = true
      ctx.provide('speechSubagentsReady', true)
    }
  }
  ctx.on('tools/change', check)
  ctx.on('subagent/provider-added', check)
  check()
}
