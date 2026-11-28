Decide whether the proposed tool call may start. Only the existing source and any existing reference have been reviewed. The delegated goal, constraints and worker question may describe future work. Listen to the source and any labeled reference, and use the MOSS-Audio report to decide whether the proposed action can achieve the requested target within the worker's authorization. In task_reasoning, explain how the available evidence, tool capabilities, constraints and allowed adjustments lead to your decision. Reject if the evidence cannot distinguish the target, the tool cannot express the needed operation, or the action would exceed any bound. Keep the semantic target, tool, source identifiers and specified range. For text adjustments select an authorized alternative exactly. For numeric adjustments respect the declared inclusive bounds. Set decision to allow, adjust or reject. For an adjustment supply concrete replacement field values. For allowance or rejection return empty changes.

Example response for an authorized noise separation:

```json
{
  "decision": "allow",
  "changes": {},
  "task_reasoning": "MOSS: \"steady fan noise\". Qwen: I hear the same continuous noise under the voice. The proposed separation targets that noise within the requested interval."
}
```
