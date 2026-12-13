/** Register this preset's skills and supply their instructions to its model. */
import { glob, readFile } from 'node:fs/promises'
import { sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-skill'

export const inject = ['skills', 'systemPrompt']
interface Config {
  role: 'router' | 'worker'
  personaFile?: string
  skills: { name: string; file: string; description: string }[]
}
export async function apply(ctx: Context, { role, personaFile = 'persona.md', skills }: Config) {
  const directory = new URL(`../../roles/${role}/`, import.meta.url)
  const resource = (file: string) => readFile(new URL(file, directory), 'utf8')
  const [persona, ...contents] = await Promise.all([resource(personaFile), ...skills.map(skill => resource(skill.file))])
  for (const [index, { name, description }] of skills.entries()) {
    ctx.skills.register({ name, description, source: 'bundled', content: contents[index] })
  }
  // Top-level procedures are always visible. Nested procedures are available through the skill tool.
  for await (const file of glob('*/**/*.md', { cwd: fileURLToPath(directory) })) {
    const content = await resource(file)
    const name = file.slice(0, -3).split(sep).join('-')
    const description = content.split('\n', 1)[0].replace(/^#\s+/, '').trim()
    ctx.skills.register({ name, description, source: 'bundled', content })
  }
  ctx.systemPrompt.section({ name: `sound-editing:${role}`, order: 1950, text: [persona, ...contents].join('\n') })
}
