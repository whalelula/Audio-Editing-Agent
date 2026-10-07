/** Typecheck against the installed published API declarations, without source aliases. */
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { root, runtime, discoverEntries } from './entries.mjs'
const require = createRequire(resolve(runtime, 'package.json'))
const ts = require('typescript')
const options = { noEmit: true, strict: true, skipLibCheck: true, allowImportingTsExtensions: true,
  target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.NodeNext,
  types: ['node'], typeRoots: [resolve(runtime, 'node_modules/@types')] }
const host = ts.createCompilerHost(options)
host.resolveModuleNames = (names, containingFile) => names.map(name => ts.resolveModuleName(name,
  name.startsWith('.') ? containingFile : resolve(runtime, 'audio-plugins/index.ts'), options, host).resolvedModule)
const entries = await discoverEntries()
const program = ts.createProgram(entries, options, host)
const diagnostics = ts.getPreEmitDiagnostics(program)
if (diagnostics.length) {
  process.stderr.write(ts.formatDiagnosticsWithColorAndContext(diagnostics, {
    getCurrentDirectory: () => root, getCanonicalFileName: name => name, getNewLine: () => '\n',
  }))
  process.exitCode = 1
}
