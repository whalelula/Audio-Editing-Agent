/** Keyless profile inspection launched through dsh's ordinary profile mechanism. */
import type { Context } from '@deepseek-ai/cordis'
export const name = 'speech-tool-audit'
export const inject = ['tools', 'loader']
export function apply(ctx: Context): void {
  void (async () => {
    await ctx.get('loader')?.await()
    process.stdout.write(JSON.stringify({ tools: ctx.tools.schemas() }) + '\n')
    ctx.get('appExit')?.(0)
  })().catch(error => {
    process.stderr.write(String(error) + '\n')
    ctx.get('appExit')?.(1)
  })
}
