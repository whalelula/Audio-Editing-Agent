"""Explicit task completion and reporting, owned by a turn context."""
import copy
import json
from pathlib import Path
import shutil
from speech_agent.audio.storage import write_json

class TaskCompletion:
    def __init__(self, project, context, *, safe_error):
        self.project, self.context, self.safe_error = project, context, safe_error

    @property
    def output_directory(self):
        path = self.context.output_directory
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _render(self, render_id):
        for render in self.context.state['renders']:
            if render['render_id'] == render_id:
                return render
        raise ValueError('Unknown render_id')

    def finish(self, render_id=None, summary='Task completed', evidence_ids=None):
        if not summary.strip():
            raise ValueError('A nonempty completion summary is required')
        render=self._render(render_id) if render_id is not None else None
        if render is not None and render['playlist']!=self.project.state['playlist']:
            raise ValueError('Cannot finalize stale render; render the current playlist')
        available = {record['observation_id']: record for record in self.context.available_observations()}
        evidence_ids = evidence_ids or []
        if any(identity not in available for identity in evidence_ids):
            raise ValueError('Unknown evidence_ids; use registered observations')
        from speech_agent.execution.evidence import concise_observation
        evidence = [concise_observation(available[identity]) for identity in evidence_ids]
        output=self.output_directory/'output.wav' if render is not None else None
        report=dict(status='completed',summary=summary,
                    output_path=str(output) if output else None,render_id=render_id,
                    instruction=self.context.instruction,
                    evidence_ids=list(evidence_ids),evidence=evidence,project_path=str(self.project.root/'project.json'))
        if render is not None:
            report.update(peak=render['peak'],over_full_scale=render['over_full_scale'])
        report_path=self.output_directory/'report.json'
        run=self.context.state
        if (run.get('completion_playlist')==self.project.state['playlist']
                and run.get('completion_report')==report
                and report_path.is_file() and json.loads(report_path.read_text())==report):
            if output is None or output.is_file():
                return report
        if output is not None:
            shutil.copyfile(render['path'],output)
        run['status']='completed'
        run['final_render_id']=render_id
        run['completion_playlist']=copy.deepcopy(self.project.state['playlist'])
        run['completion_report']=copy.deepcopy(report)
        run.pop('stopped',None)
        write_json(report_path,report)
        self.context.save('finished',report)
        return report

    def stop(self,reason):
        if not reason.strip():
            raise ValueError('A nonempty stop reason is required')
        if self.context.state.get('completion_report'):
            raise ValueError('Cannot stop an already finalized output')
        report=dict(status='uncertain',output_path=None,instruction=self.context.instruction,
                    reason=reason,stage='workflow',
                    project_path=str(self.project.root/'project.json'))
        self.context.state['stopped']=True
        self.context.state['status']='uncertain'
        write_json(self.output_directory/'report.json',report)
        self.context.save('stopped',report)
        return report

    def finalize(self, error: str | None = None, *, stage='agent'):
        """Report explicit completion only; never render or finish on the agent's behalf."""
        with self.project.lock:
            run=self.context.state
            error=error or run.get('agent_error')
            if run.get('stopped'):
                report=json.loads((self.output_directory/'report.json').read_text())
                if error:
                    report['error']=error
                    write_json(self.output_directory/'report.json',report)
                    self.context.save('agent_failed',{'error':error})
                return report
            report=None
            previous=None
            report_path=self.output_directory/'report.json'
            try:
                if report_path.is_file():
                    previous=json.loads(report_path.read_text())
                completion=run.get('completion_report')
                if completion and run.get('completion_playlist')==self.project.state['playlist']:
                    output=completion.get('output_path')
                    if output is None or Path(output).is_file():
                        report=copy.deepcopy(completion)
            except Exception as exc:
                error='; '.join(message for message in (error,self.safe_error(exc)) if message)
            if report is None:
                report={'status':'incomplete','output_path':None,
                        'instruction':self.context.instruction,
                        'reason':'Agent ended without explicitly finishing the current task',
                        'stage':stage,
                        'project_path':str(self.project.root/'project.json')}
            if error:
                report['status']='agent_error'
                report['error']=error
                run['agent_error']=error
            changed=previous!=report or run.get('status')!=report['status']
            run['status']=report['status']
            if changed:
                write_json(report_path,report)
                self.context.save('agent_ended',{'status':report['status']})
            return report
