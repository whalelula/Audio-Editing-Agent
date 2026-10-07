/** Bundle project-owned TypeScript; official package imports remain public and external. */
import { createRequire } from 'node:module'
import { mkdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { root, runtime, discoverEntries } from './entries.mjs'
const require = createRequire(resolve(runtime, 'package.json'))
const { build } = require('esbuild')
await mkdir(resolve(runtime, 'audio-plugins'), { recursive: true })
await writeFile(resolve(runtime, 'audio-plugins/package.json'), JSON.stringify({ name: 'speech-agent-audio', private: true, type: 'module' }))
await build({ entryPoints: await discoverEntries(),
  outdir: resolve(runtime, 'audio-plugins/lib'), outbase: root, bundle: true,
  format: 'esm', platform: 'node', target: 'node22', packages: 'external', splitting: true,
})
