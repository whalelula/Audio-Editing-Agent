/** Project-owned plugin entries shared by building and typechecking. */
import { readdir } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
export const root = dirname(fileURLToPath(import.meta.url))
export async function discoverEntries(directory = root) {
  const directories = (await readdir(directory, { withFileTypes: true }))
    .filter(entry => entry.isDirectory() && entry.name !== 'node_modules')
    .sort((a, b) => a.name.localeCompare(b.name))
  const entries = []
  for (const entry of directories) {
    const files = await readdir(resolve(directory, entry.name))
    if (files.includes('index.ts')) entries.push(resolve(directory, entry.name, 'index.ts'))
  }
  return entries
}
export const runtime = resolve(process.argv[2] ?? resolve(root, '../.runtime/packages/dsh-0.2.0-rc.2'))
