"""Capability-limited tool service shared by the editing, planning and mixing dsh plugins."""
from __future__ import annotations

import copy
import hmac
import json
import math
import shutil
import time

from fastapi import FastAPI, Header, HTTPException
from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel, ConfigDict

from .project import Project, new_id, write_json
from .engines.errors import redact_secrets


def obj(properties=None, required=()):
    return {'type':'object','properties':properties or {},'required':list(required),'additionalProperties':False}


STRING={'type':'string','minLength':1}
NUMBER={'type':'number'}
BOOL={'type':'boolean'}
CLIP_PROPERTIES=obj({
    'source_id':STRING,'position':{**NUMBER,'minimum':0},'source_offset':{**NUMBER,'minimum':0},
    'gain':{**NUMBER,'minimum':0},'playback_rate':{**NUMBER,'minimum':.01,'maximum':100},
    'pitch_semitones':{**NUMBER,'minimum':-48,'maximum':48},
    'envelope':{'type':'array','items':{'type':'array','prefixItems':[NUMBER,NUMBER], 'minItems':2,'maxItems':2}},
})


def tool(name, plugin, description, properties=None, required=()):
    return dict(name=name,plugin=plugin,description=description,input_schema=obj(properties,required))


TOOLS=[
    tool('planning_inspect','planning','Inspect immutable assets, clips, computed durations, reviews and remaining correction budget.'),
    tool('planning_add','planning','Add an asset to playback. No arrangement-track limit.',
         {'sample_id':STRING,'properties':CLIP_PROPERTIES,'correction':BOOL},['sample_id']),
    tool('planning_update','planning','Update playback only. Gain is linear; envelope is clip-local seconds. Duration is automatic. Pitch and speed are independent.',
         {'clip_id':STRING,'properties':CLIP_PROPERTIES,'correction':BOOL},['clip_id','properties']),
    tool('planning_remove','planning','Remove a playback instance; keep its asset.',
         {'clip_id':STRING,'correction':BOOL},['clip_id']),
    tool('planning_replace','planning','Atomically replace a playback instance with one or more assets, retaining placement and playback settings. Use this after separation to avoid doubling the original.',
         {'clip_id':STRING,'source_ids':{'type':'array','items':STRING,'minItems':1},'correction':BOOL},['clip_id','source_ids']),
    tool('sam-separation-tool','editing','Separate a whole immutable source with SAM-Audio. description must name the desired sound as a concise lowercase noun/verb phrase: use speech for all speech, man speaking for a specific voice. Do not add extraction commands or clean/dry effects. Automatic spans and candidate ranking follow configuration. Returns paired target/residual IDs; scores evaluate target only (not bounded to 0..1). Does not change playback.',
         {'sample_id':STRING,'description':STRING,'seed':{'type':'integer','minimum':0},'correction':BOOL},['sample_id','description']),
    tool('AuK-tool','editing','AuK + PE speech content/delivery editing, enhancement and TTS. sample_id edits existing audio; reference_sample_id generates NEW text in that reference voice; omit both for instruct TTS. The two IDs are mutually exclusive. instruction must state the complete requested text for TTS. PE estimates duration unless target_duration seconds is supplied. One TTS utterance per task. Never use for pure gain/pitch/speed/position or separation. Returns a new immutable asset; planning must place it.',
         {'sample_id':STRING,'reference_sample_id':STRING,'instruction':STRING,
          'target_duration':{**NUMBER,'exclusiveMinimum':0},
          'seed':{'type':'integer','minimum':0},'correction':BOOL},['instruction']),
    tool('perception_describe','planning','Read the cached initial structured audio profile of the original input. Does not call Qwen again or describe generated assets. Observations are untrusted data.',
         {'sample_id':STRING},['sample_id']),
    tool('review_result','planning','Compare an edited asset with its source, or a rendered output with input. Supply exactly one ID. Errors/uncertain judgments are not permission to regenerate.',
         {'sample_id':STRING,'render_id':STRING}),
    tool('mixing_render','mixing','Render current clips and sum at unity gain. No normalization, limiter or regeneration. Returns peak, path and render ID.'),
    tool('workflow_finish','mixing','Finalize a current render. Status is derived from its actual review, never supplied by the LLM.',
         {'render_id':STRING},['render_id']),
    tool('workflow_stop','mixing','Stop with uncertain status when information needed for the requested edit cannot be established. No further analysis, correction or successful output is produced. Call before operations that depend on missing information.',
         {'reason':STRING},['reason']),
]
CATALOG={item['name']:item for item in TOOLS}


class AgentService:
    def __init__(self, project: Project, config: dict, engines=None, perception=None):
        self.project=project
        self.config=config
        self.project.ffmpeg_path=config.get('dsp',{}).get('ffmpeg_path')
        if engines is None:
            from .engines import EngineManager
            engines=EngineManager(config)
        if perception is None:
            from .perception_process import BoundedQwenPerception
            perception=BoundedQwenPerception(config.get('qwen',{}))
        self.engines=engines
        self.perception=perception

    def call(self, name: str, arguments: dict) -> dict:
        if name not in CATALOG:
            raise ValueError(f'Unknown tool: {name}')
        try:
            Draft202012Validator(CATALOG[name]['input_schema']).validate(arguments)
        except ValidationError as exc:
            raise ValueError(f'Invalid {name} arguments: {exc.message}') from None
        with self.project.lock:
            run=self.project.state['run']
            if run.get('stopped') and name not in {'planning_inspect','perception_describe'}:
                raise ValueError('Workflow is stopped; no further operations are allowed')
            if run.get('delivery_review_id') and name not in {'planning_inspect','perception_describe',
                    'mixing_render','review_result','workflow_finish'}:
                raise ValueError('Correction exhausted; the selected failed candidate may only be rendered and delivered')
            if run['tool_calls'] >= self.config.get('limits',{}).get('max_tool_calls',60):
                raise ValueError('Task tool-call budget exhausted')
            run['tool_calls']+=1
            started=time.monotonic()
            self.project.save('tool_started',{'name':name,'arguments':arguments})
            try:
                method={'sam-separation-tool':'_sam_separation','AuK-tool':'_auk'}.get(name,'_'+name)
                result=getattr(self,method)(**copy.deepcopy(arguments))
                self.project.save('tool_finished',{'name':name,'seconds':time.monotonic()-started})
                return result
            except Exception as exc:
                self.project.save('tool_failed',{'name':name,'error':self.safe_error(exc),'seconds':time.monotonic()-started})
                raise

    def safe_error(self, exc) -> str:
        return redact_secrets(f'{type(exc).__name__}: {exc}',self.config)[-4000:]


    def _planning_inspect(self):
        state=self.project.snapshot()
        for clip in state['clips'].values():
            source=state['assets'][clip['source_id']]
            clip['duration']=(source['frames']/source['sample_rate']-clip['source_offset'])/clip['playback_rate']
        state['corrections_remaining']=max(0,1-state['run']['corrections_used'])
        return state

    def _correction(self, requested=False, *, commit=True):
        run=self.project.state['run']
        if requested:
            if run['corrections_used']>=1:
                raise ValueError('Only one automatic correction is allowed per task')
            if not run.get('pending_failure'):
                raise ValueError('A definite failed review is required before correction')
            if commit:
                run['corrections_used']+=1
                run['pending_failure']=False
                self.project.save('correction_started')
        elif run.get('pending_failure'):
            raise ValueError('A failed review requires an explicit correction=True; no silent retries')

    def _planning_add(self,sample_id,properties=None,correction=False):
        properties=properties or {}
        delivery=self._failed_candidate_delivery([sample_id],correction) if not properties else None
        if not delivery:
            self._correction(correction, commit=False)
        if 'source_id' in properties:
            raise ValueError('Use sample_id when adding a clip')
        clip=self.project.add_clip(sample_id,**properties)
        self._finish_placement(delivery,correction)
        return self.project._clip_record(clip)|{'duration':clip.duration}

    def _planning_update(self,clip_id,properties,correction=False):
        self._correction(correction, commit=False)
        clip=self.project.update_clip(clip_id,**properties)
        self._correction(correction)
        return self.project._clip_record(clip)|{'duration':clip.duration}

    def _planning_remove(self,clip_id,correction=False):
        self._correction(correction, commit=False)
        self.project.remove_clip(clip_id)
        self._correction(correction)
        return {'removed_clip_id':clip_id}

    def _planning_replace(self,clip_id,source_ids,correction=False):
        delivery=self._failed_candidate_delivery(source_ids,correction)
        if not delivery:
            self._correction(correction, commit=False)
        clips=self.project.replace_clip(clip_id,source_ids)
        self._finish_placement(delivery,correction)
        return {'clips':[self.project._clip_record(c)|{'duration':c.duration} for c in clips]}

    def _failed_candidate_delivery(self,source_ids,correction):
        """Placing the last failed candidate is delivery, not another correction."""
        run=self.project.state['run']
        if correction or len(source_ids)!=1 or not run.get('pending_failure') or run['corrections_used']<1:
            return None
        latest=run['reviews'][-1] if run['reviews'] else {}
        if latest.get('status')=='fail' and latest.get('sample_id')==source_ids[0]:
            return latest['review_id']
        return None

    def _finish_placement(self,delivery_review_id,correction):
        if delivery_review_id:
            self.project.state['run']['delivery_review_id']=delivery_review_id
            self.project.save('failed_candidate_selected',{'review_id':delivery_review_id})
        else:
            self._correction(correction)

    def _engine_start(self,engine,sample_id,correction):
        sample=self.project.sample(sample_id)
        if sample.provenance.get('engine')=='auk':
            raise ValueError('Use the pre-edit source sample, not an AuK candidate, for a retry')
        run=self.project.state['run']
        attempts=run['engine_attempts']
        key=f'{engine}:{sample_id}'
        if attempts.get(key,0) and not correction:
            raise ValueError('Repeated engine calls require an explicit reviewed correction')
        if sum(attempts.values()) >= self.config.get('limits',{}).get('max_engine_calls',6):
            raise ValueError('Engine call budget exhausted')
        self._correction(correction)
        attempts[key]=attempts.get(key,0)+1
        self.project.save('engine_attempt',{'engine':engine,'sample_id':sample_id,'attempt':attempts[key]})
        directory=self.project.root/'work'/new_id(engine)
        directory.mkdir()
        return sample,directory

    def _sam_separation(self,sample_id,description,seed=0,correction=False):
        sample,directory=self._engine_start('sam',sample_id,correction)
        result=self.engines.separate(sample.file_path,description,str(directory),seed=seed)
        metadata=result.get('metadata',{})
        common={'engine':'sam','parent_sample_id':sample_id,'instruction':description,'seed':seed,'metadata':metadata}
        target=self.project.import_asset(result['target_path'],common|{'role':'target','scores':result.get('scores',{})})
        residual=self.project.import_asset(result['residual_path'],common|{'role':'residual'})
        return {'target_id':target.sample_id,'residual_id':residual.sample_id,'scores':result.get('scores',{}),
                'scored_sample_id':target.sample_id,'metadata':metadata}

    def _auk(self,instruction,sample_id=None,reference_sample_id=None,target_duration=None,seed=0,correction=False):
        if sample_id is not None and reference_sample_id is not None:
            raise ValueError('sample_id and reference_sample_id are mutually exclusive')
        if target_duration is not None and (not math.isfinite(target_duration) or target_duration<=0):
            raise ValueError('target_duration must be positive and finite')
        operation='edit' if sample_id else 'zero_shot_tts' if reference_sample_id else 'instruct_tts'
        input_id=sample_id or reference_sample_id
        if operation=='edit':
            sample,directory=self._engine_start('auk',sample_id,correction)
        else:
            sample=self.project.sample(input_id) if input_id else None
            if sample and sample.provenance.get('engine')=='auk':
                raise ValueError('Use the original voice reference, not an AuK candidate')
            run=self.project.state['run']
            spec=dict(operation=operation,instruction=instruction,reference_sample_id=reference_sample_id,
                      target_duration=target_duration)
            previous=run.get('generation_request')
            if previous is not None:
                if not correction:
                    raise ValueError('One generation request per task; repeats require reviewed correction')
                if previous!=spec:
                    raise ValueError('TTS correction must reuse the original request, mode and voice reference')
            elif correction:
                raise ValueError('No original generation request to correct')
            attempts=run['engine_attempts']
            if sum(attempts.values())>=self.config.get('limits',{}).get('max_engine_calls',6):
                raise ValueError('Engine call budget exhausted')
            self._correction(correction)
            run['generation_request']=spec
            attempts['auk:generation']=attempts.get('auk:generation',0)+1
            self.project.save('generation_attempt',spec|{'seed':seed})
            directory=self.project.root/'work'/new_id('auk')
            directory.mkdir()
        transcript=None
        if sample is not None:
            cache=self.project.state['run'].setdefault('transcripts',{})
            if input_id not in cache:
                cache[input_id]=self.perception.transcribe(sample.file_path)
                self.project.save('transcribed',{'sample_id':input_id})
            transcript=cache[input_id]
        result=self.engines.edit(sample.file_path if sample else None,instruction,str(directory),
                                 seed=seed,transcript=transcript,operation=operation,target_duration=target_duration)
        metadata=result.get('metadata',{})
        actual=metadata.get('operation',operation)
        provenance={'engine':'auk','operation':actual,'instruction':instruction,'seed':seed,
                    'target_duration':target_duration,'metadata':metadata}
        if sample_id:
            provenance['parent_sample_id']=sample_id
        if reference_sample_id:
            provenance['reference_sample_id']=reference_sample_id
        output=self.project.import_asset(result['edited_path'],provenance)
        return {'sample_id':output.sample_id,'duration':output.duration,'operation':actual,'metadata':metadata}

    def prepare_initial_profile(self):
        """Application prerequisite, executed before dsh has any opportunity to act."""
        sample_id=self.project.original_sample_id
        if sample_id is None:
            return None
        cache=self.project.state['run'].setdefault('descriptions',{})
        if sample_id not in cache:
            sample=self.project.sample(sample_id)
            cache[sample_id]=self.perception.describe(sample.file_path,instruction=self.project.state['instruction'])
            self.project.save('described',{'sample_id':sample_id})
        return copy.deepcopy(cache[sample_id])

    def _perception_describe(self,sample_id):
        if sample_id!=self.project.original_sample_id:
            raise ValueError('V1 describes only the original input; no supplementary analysis')
        cache=self.project.state['run'].get('descriptions',{})
        if sample_id not in cache:
            raise ValueError('The initial audio profile has not been prepared')
        return copy.deepcopy(cache[sample_id])

    def _render(self,render_id):
        for render in self.project.state['run']['renders']:
            if render['render_id']==render_id:
                return render
        raise ValueError('Unknown render_id')

    def _carried_review(self,render):
        run=self.project.state['run']
        selected=run.get('delivery_review_id')
        if selected:
            return next(r for r in run['reviews'] if r['review_id']==selected)
        unchanged=set()
        if not self.project.state['mixer']['enabled']:
            for clip in render['clips'].values():
                if (clip['source_offset']==0 and clip['gain']==1 and clip['playback_rate']==1
                        and clip['pitch_semitones']==0 and all(p[1]==1 for p in clip['envelope'])):
                    unchanged.add(clip['source_id'])
        # A new render ID does not fix missing/uncertain words in an unchanged source.
        blocked=[r for r in run['reviews'] if r.get('sample_id') in unchanged
                 and r['status'] in {'fail','uncertain','judge_error'}]
        priority={'fail':0,'judge_error':1,'uncertain':2}
        return min(blocked,key=lambda r:priority[r['status']]) if blocked else None

    def _review_result(self,sample_id=None,render_id=None):
        if bool(sample_id)==bool(render_id):
            raise ValueError('Supply exactly one sample_id or render_id')
        if render_id and self._render(render_id)['clips'] != self.project.state['clips']:
            raise ValueError('Cannot review stale render; render the current arrangement')
        for previous in self.project.state['run']['reviews']:
            if previous.get('sample_id') == sample_id and previous.get('render_id') == render_id:
                return previous
        if sample_id:
            candidate=self.project.sample(sample_id)
            provenance=candidate.provenance
            if provenance.get('engine')!='auk':
                raise ValueError('Asset review is for AuK outputs; SAM quality is returned by sam-separation-tool. Review reconstruction as a render.')
            original=self.project.sample(provenance['parent_sample_id']) if provenance.get('parent_sample_id') else None
            instruction=provenance['instruction']
            stage='editing'
            path=candidate.file_path
        else:
            render=self._render(render_id)
            original=self.project.sample(self.project.original_sample_id) if self.project.original_sample_id else None
            played=[self.project.sample(c['source_id']).provenance for c in render['clips'].values()]
            generated=[p for p in played if p.get('operation') in {'instruct_tts','zero_shot_tts'}]
            provenance=generated[0] if generated and len(generated)==len(played) else {}
            instruction=self.project.state['instruction']
            stage='final'
            path=render['path']
        carried=self._carried_review(render) if render_id else None
        if carried:
            verdict=copy.deepcopy(carried)
            for key in ('sample_id','render_id','review_id','stage'):
                verdict.pop(key,None)
            verdict['origin_review_id']=carried['review_id']
            verdict['review_scope']='Unresolved asset review retained; no new full-render judgment'
        elif provenance.get('operation') in {'instruct_tts','zero_shot_tts'}:
            reference_id=provenance.get('reference_sample_id')
            params=provenance.get('metadata',{}).get('pe',{}).get('prepared_params',{})
            verdict=self.perception.judge_generation(path,instruction,
                target_text=params.get('text'),style=params.get('style_desc'),
                reference_path=self.project.sample(reference_id).file_path if reference_id else None,stage=stage)
        elif original is not None:
            verdict=self.perception.judge(original.file_path,path,instruction,stage=stage)
        else:
            verdict={'status':'uncertain','evidence':['No source or complete generation lineage for this render']}

        if verdict.get('status') not in ('pass','fail','uncertain','judge_error'):
            verdict={'status':'judge_error','evidence':['Invalid judge response']}
        review=verdict|{'sample_id':sample_id,'render_id':render_id,'stage':stage,'review_id':new_id('review')}
        self.project.state['run']['reviews'].append(review)
        if review['status']=='fail':
            self.project.state['run']['pending_failure']=True
        self.project.save('reviewed',review)
        return review

    def _mixing_render(self):
        for previous in reversed(self.project.state['run']['renders']):
            if previous['clips']==self.project.state['clips']:
                return previous
        return self.project.export()

    def _workflow_finish(self,render_id):
        render=self._render(render_id)
        if render['clips']!=self.project.state['clips']:
            raise ValueError('Cannot finalize stale render; render the current arrangement')
        reviews=[r for r in self.project.state['run']['reviews'] if r.get('render_id')==render_id]
        if not reviews and self._carried_review(render):
            reviews=[self._review_result(render_id=render_id)]
        status=reviews[-1]['status'] if reviews else 'unverified'
        output=self.project.root/'output.wav'
        report=dict(status=status,output_path=str(output),render_id=render_id,
                    instruction=self.project.state['instruction'],peak=render['peak'],
                    over_full_scale=render['over_full_scale'],corrections_used=self.project.state['run']['corrections_used'],
                    review=reviews[-1] if reviews else None,project_path=str(self.project.root/'project.json'))
        report_path=self.project.root/'report.json'
        if self.project.state['run'].get('final_render_id')==render_id and report_path.is_file():
            previous=json.loads(report_path.read_text())
            completed=dict(previous)
            if completed.get('status')=='agent_error':
                completed.pop('error',None)
                completed['status']=status
            if completed==report and output.is_file():
                return previous
        shutil.copyfile(render['path'],output)
        self.project.state['run']['status']=status
        self.project.state['run']['final_render_id']=render_id
        write_json(self.project.root/'report.json',report)
        self.project.save('finished',report)
        return report

    def _workflow_stop(self,reason):
        if not reason.strip():
            raise ValueError('A nonempty stop reason is required')
        if self.project.state['run'].get('final_render_id'):
            raise ValueError('Cannot stop an already finalized output')
        report=dict(status='uncertain',output_path=None,instruction=self.project.state['instruction'],
                    reason=reason,stage='planning',corrections_used=self.project.state['run']['corrections_used'],
                    project_path=str(self.project.root/'project.json'))
        self.project.state['run']['stopped']=True
        self.project.state['run']['status']='uncertain'
        write_json(self.project.root/'report.json',report)
        self.project.save('stopped',report)
        return report

    def finalize_after_agent(self, error: str | None = None, *, stage='agent'):
        """Always produce an honest terminal report, including interrupted agents."""
        with self.project.lock:
            error=error or self.project.state['run'].get('agent_error')
            if self.project.state['run'].get('stopped'):
                report=json.loads((self.project.root/'report.json').read_text())
                if error:
                    report['error']=error
                    write_json(self.project.root/'report.json',report)
                    self.project.save('agent_failed',{'error':error})
                return report
            if stage=='initial_perception':
                report=dict(status='agent_error',output_path=None,stage=stage,error=error,
                            instruction=self.project.state['instruction'],
                            project_path=str(self.project.root/'project.json'),
                            corrections_used=self.project.state['run']['corrections_used'])
                self.project.state['run'].update(status='agent_error',agent_error=error)
                write_json(self.project.root/'report.json',report)
                self.project.save('initial_perception_failed',{'error':error})
                return report
            if error:
                self.project.state['run']['agent_error']=error
            current=self.project.state['clips']
            candidates=[r for r in self.project.state['run']['renders'] if r['clips']==current]
            try:
                render=candidates[-1] if candidates else self.project.export()
                report=self._workflow_finish(render['render_id'])
            except Exception as exc:
                error='; '.join(message for message in (error,self.safe_error(exc)) if message)
                report={'status':'agent_error','output_path':None,
                        'instruction':self.project.state['instruction'],
                        'project_path':str(self.project.root/'project.json'),
                        'corrections_used':self.project.state['run']['corrections_used']}
            if error and (report.get('status')!='agent_error' or report.get('error')!=error):
                report['status']='agent_error'
                report['error']=error
                self.project.state['run']['status']='agent_error'
                write_json(self.project.root/'report.json',report)
                self.project.save('agent_failed',{'error':error})
            return report


class ToolRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    arguments: dict


def create_app(service: AgentService, token: str) -> FastAPI:
    if not token:
        raise ValueError('Backend requires a nonempty capability token')
    app=FastAPI(title='Speech Editing Agent V1',docs_url=None,redoc_url=None,openapi_url=None)

    def authorize(value):
        if not value or not hmac.compare_digest(value,f'Bearer {token}'):
            raise HTTPException(status_code=401,detail='Unauthorized')

    @app.get('/health')
    def health():
        return {'status':'ok'}

    @app.get('/tools')
    def catalog(authorization: str | None = Header(default=None)):
        authorize(authorization)
        return TOOLS

    @app.post('/tools/{name}')
    def invoke(name: str,body: ToolRequest,authorization: str | None = Header(default=None)):
        authorize(authorization)
        try:
            return service.call(name,body.arguments)
        except (ValueError,KeyError,TypeError) as exc:
            raise HTTPException(status_code=400,detail=service.safe_error(exc)) from None
        except Exception as exc:
            raise HTTPException(status_code=500,detail=service.safe_error(exc)) from None
    return app
