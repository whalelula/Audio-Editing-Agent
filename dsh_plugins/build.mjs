/** Stage the installable bundle alongside the installed official host modules. */
import { createRequire } from 'node:module'
import { cp, mkdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { root, runtime, discoverEntries } from './entries.mjs'
const require = createRequire(resolve(runtime, 'package.json'))
const { build } = require('esbuild')
const stage = resolve(runtime, 'audio-plugins')
await mkdir(stage, { recursive: true })
await build({ entryPoints: await discoverEntries(), outdir: resolve(stage, 'lib'), outbase: root, bundle: true,
  format: 'esm', platform: 'node', target: 'node22', packages: 'external', splitting: true })
for (const file of ['package.json', 'cordis.patch.yml', 'roles'])
  await cp(resolve(root, file), resolve(stage, file), { recursive: true })
