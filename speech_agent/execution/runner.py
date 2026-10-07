"""One lifecycle for single tasks and resident conversations."""
from __future__ import annotations

import copy

from speech_agent.models.errors import redact_secrets
from speech_agent.execution.context import TurnContext
from speech_agent.execution.tools import ToolExecutor
from speech_agent.execution.turns import TurnTransaction, recover_interrupted_turn


class TurnRunner:
    """Drain admitted tools before deciding whether playback can be committed."""

    def __init__(self, project, config, *, router, service_factory=ToolExecutor):
        self.project, self.config = project, config
        self.router, self.service_factory = router, service_factory
        self.unsafe = False
        self.pending_service = None

    def run(self, instruction, execute, *, root_id, generation, output_dir=None,
            on_begin=None, cancel_agent=None):
        if self.unsafe:
            raise RuntimeError('An audio request is still stopping; reopen this session after it stops')
        transaction = TurnTransaction(self.project, instruction)
        service = None
        report = None
        error = None
        cancelled = False
        response = ''
        try:
            transaction.begin()
            if output_dir is not None:
                transaction.context.update(output_dir=str(output_dir))
            if on_begin is not None:
                on_begin(transaction.context)
            settings = copy.deepcopy(self.config)
            settings.setdefault('qwen', {})['worker_log'] = str(transaction.directory / 'qwen.log')
            service = self.service_factory(self.project, settings, context=transaction.context)
            self.router.attach(service, root_id=root_id, generation=generation)
            result = execute(transaction.context)
            response = redact_secrets(result.get('final_response', ''), self.config)
            if result.get('returncode'):
                error = 'dsh turn failed: ' + str(result.get('reason', 'unknown'))
        except KeyboardInterrupt:
            cancelled = True
            error = 'Cancelled by user; playback restored'
        except Exception as exc:
            error = self.router.safe_error(exc)
        finally:
            if error:
                errors = self.router.cancel()
                if cancel_agent is not None:
                    try:
                        cancel_agent()
                    except Exception as exc:
                        errors.append(self.router.safe_error(exc))
                if errors:
                    error += '; cancellation: ' + '; '.join(errors)
            try:
                self.router.detach()
            except Exception:
                # No state decision or resource disposal until admitted calls drain.
                self.unsafe = True
                self.pending_service = service
                raise
            if service is not None:
                try:
                    report = service.finalize_after_agent(error, stage='agent')
                except Exception as exc:
                    error = '; '.join(part for part in (error, self.router.safe_error(exc)) if part)
                    report = dict(status='agent_error', error=error, output_path=None)
                close_errors = service.close()
                if close_errors:
                    error = '; '.join(part for part in (error, *close_errors) if part)
                    report.update(status='agent_error', error=error)
        if report is None:
            report = dict(status='agent_error', error=error, output_path=None)
        if cancelled:
            report.update(status='cancelled', error=error)
        report['assistant_response'] = response
        if TurnContext.index(self.project.root).get('active_turn') != transaction.id:
            report.update(committed=False)
            return report
        return transaction.finish(report)

    def recover(self):
        """Finish a delayed drain before restoring playback or closing clients."""
        if self.unsafe:
            self.router.detach(timeout=None)
            recover_interrupted_turn(self.project)
            if self.pending_service is not None:
                self.pending_service.close()
                self.pending_service = None
            self.unsafe = False
