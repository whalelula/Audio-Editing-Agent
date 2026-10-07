/** Inject one disk-read failure to exercise the controller's reader cleanup. */
import { existsSync, unlinkSync, writeFileSync } from 'node:fs'
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-session-persistence-jsonl'

export const name = 'failing-session-reader'
export const inject = ['sessionPersistence']
export function apply(ctx: Context, config: { marker: string; closed: string }): void {
  const persistence = ctx.sessionPersistence
  const open = persistence.open.bind(persistence)
  persistence.open = async (id, mode) => {
    const reader = await open(id, mode)
    if (mode !== 'read' || !existsSync(config.marker)) return reader
    const close = reader.close.bind(reader)
    reader.read = async () => {
      unlinkSync(config.marker)
      throw new Error('injected session read failure')
    }
    reader.close = async () => {
      await close()
      writeFileSync(config.closed, 'closed')
    }
    return reader
  }
}
