/** Shared transport; project state and validation belong to the Python backend. */
import { request as httpRequest, type IncomingMessage } from 'node:http'
import { request as httpsRequest } from 'node:https'
import type { Context } from '@deepseek-ai/cordis'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from './session-control/index.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    speechEditingReady: true
    speechGenerationReady: true
    speechPythonReady: true
    speechWorkflowReady: true
    speechSeparationReady: true
  }
}

interface CatalogTool {
  name: string
  description: string
  input_schema: Record<string, unknown>
  plugin: string
}

export interface DomainConfig {
  systemPrompt: string
  toolNames: string[]
}

function connection() {
  const url = process.env.SPEECH_AGENT_URL
  if (!url) throw new Error('SPEECH_AGENT_URL is required')
  const parsed = new URL(url)
  if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Backend URL must use HTTP(S)')
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (process.env.SPEECH_AGENT_TOKEN) headers.Authorization = `Bearer ${process.env.SPEECH_AGENT_TOKEN}`
  const timeoutMs = Number(process.env.SPEECH_AGENT_TOOL_TIMEOUT_MS ?? '1800000')
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new Error('Invalid tool timeout')
  return { url: url.replace(/\/$/, ''), headers, timeoutMs }
}

/** Register a fixed domain's catalog through Cordis-owned tool effects. */
export async function registerDomain(ctx: Context, domains: readonly string[], config: DomainConfig): Promise<void> {
  const { url, headers, timeoutMs } = connection()
  const response = await fetch(`${url}/tools`, { headers, signal: AbortSignal.timeout(15000) })
  if (!response.ok) throw new Error(`Audio catalog HTTP ${response.status}: ${await response.text()}`)
  const catalog = await response.json() as CatalogTool[]
  if (!Array.isArray(catalog)) throw new Error('Audio catalog must be an array')
  const selected = catalog.filter(item => domains.includes(item.plugin) && config.toolNames.includes(item.name))
  const missing = config.toolNames.filter(name => !selected.some(tool => tool.name === name))
  if (missing.length) throw new Error(`Configured audio tools missing from backend: ${missing.join(', ')}`)
  const definitions: ToolDefinition[] = []
  for (const tool of selected) {
    if (!tool.name || !tool.description || typeof tool.input_schema !== 'object') throw new Error('Malformed audio catalog entry')
    // Raw JSON Schema is retained verbatim. The backend validates model arguments.
    const definition: ToolDefinition = {
      name: tool.name,
      description: tool.description,
      parameters: tool.input_schema,
      timeoutMs,
      output: {
        schema: {},
        render(_args, value) { return [{ type: 'text', text: JSON.stringify(value) }] },
      },
      async execute(args, exec) {
        const identity = ctx.get('speechSessionBinding')?.capture(exec.agent)
        if (!identity) {
          throw new Error('Session is not bound to this audio project')
        }
        const signal = AbortSignal.any([exec.signal, AbortSignal.timeout(timeoutMs)])
        const result = await new Promise<IncomingMessage>((resolve, reject) => {
          const request = (url.startsWith('https:') ? httpsRequest : httpRequest)(
            `${url}/tools/${encodeURIComponent(tool.name)}`,
            { method: 'POST', headers, signal, timeout: timeoutMs }, resolve,
          )
          request.on('error', reject)
          request.end(JSON.stringify({ arguments: args, ...identity }))
        })
        let body = ''
        for await (const chunk of result.setEncoding('utf8')) body += chunk
        if (result.statusCode! < 200 || result.statusCode! >= 300) {
          throw new Error(`${tool.name} HTTP ${result.statusCode}: ${body}`)
        }
        return JSON.parse(body)
      },
    }
    ctx.tools.register(definition)
    definitions.push(definition)
  }
  ctx.systemPrompt.section({
    name: `audio:${domains.join(',')}`,
    order: 2000,
    text: ({ scope }) => definitions.some(tool => ctx.tools.get(tool.name, scope) !== undefined)
      ? config.systemPrompt : '',
  })
}
