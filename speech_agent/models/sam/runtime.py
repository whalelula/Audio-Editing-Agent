"""Full-source SAM inference with staged memory use and official candidate scoring."""
from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path
import random
import uuid


def sam_overrides(checkpoint, t5_path, span_checkpoint=None):
    cfg = json.loads((Path(checkpoint) / 'config.json').read_text())
    return {'text_encoder': {**cfg.get('text_encoder', {}), 'name': t5_path},
            'vision_encoder': {**cfg.get('vision_encoder', {}), 'batch_size': 1},
            # Official scoring is applied sequentially below, not disabled as a policy.
            'text_ranker': None, 'visual_ranker': None, 'span_predictor': span_checkpoint}


def request_seeds(seed, count):
    seed = int(seed) % (2**32)
    return {'span': seed,
            'generate': [(seed + i) % (2**32) for i in range(count)],
            'clap': [(seed + 0x9e3779b9 + i) % (2**32) for i in range(count)]}


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_candidate(records):
    if not records:
        raise ValueError('No separation candidates')
    for record in records:
        clap = float(record['clap_score'])
        overall = record['scores']['JudgeOverall']
        if len(overall) != 1:
            raise ValueError('Expected one JudgeOverall per candidate')
        judge = float(overall[0])
        score = 5.0 * clap + judge
        if not all(math.isfinite(x) for x in (clap, judge, score)):
            raise ValueError('Candidate scores must be finite')
        record['combined_score'] = score
    # max returns the first item on a tie; records are in generation order.
    return max(records, key=lambda item: item['combined_score'])


def save_candidate(target, residual, sample_rate, frames, directory):
    import numpy as np
    from speech_agent.models.output import save_wave
    arrays = []
    for wave in (target, residual):
        if hasattr(wave, 'detach'):
            wave = wave.detach().float().cpu().numpy()
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim != 1 or frames < 1 or not np.isfinite(wave).all():
            raise ValueError('SAM must return finite mono audio')
        if len(wave) < frames:
            raise ValueError('SAM output shorter than input; refusing silent padding')
        arrays.append(wave)
    return {'target_path': save_wave(arrays[0][:frames], sample_rate, directory, 'target'),
            'residual_path': save_wave(arrays[1][:frames], sample_rate, directory, 'residual'),
            'trimmed_model_padding_frames': [len(x) - frames for x in arrays]}


def save_trace(metadata, directory):
    destination = Path(directory) / f'separation-{uuid.uuid4().hex}.json'
    with destination.open('x') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return str(destination.resolve())


def load_clap_ranker(checkpoint):
    """Use official scoring, but prevent CLAP's constructor from choosing cuda:0."""
    import torch
    import laion_clap
    from laion_clap.training import data
    from sam_audio.ranking.clap import ClapRanker

    class CpuClapRanker(ClapRanker):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.laion_data_module = data
            self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-tiny', device='cpu')
            # Match SAM's official loader, including trusted CLAP checkpoint metadata.
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
            if next(iter(state)).startswith('module.'):
                state = {key[7:]: value for key, value in state.items()}
            state.pop('text_branch.embeddings.position_ids', None)
            self.model.model.load_state_dict(state)
            self.model.eval()

    return CpuClapRanker()


def decode_sequentially(decode, features, *, transformer):
    """Preserve the full timeline, release inactive DiT weights during decoding."""
    import torch
    device = next(transformer.parameters()).device
    try:
        transformer.cpu()
        if device.type == 'cuda':
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        return torch.cat([decode(features[i:i+1]) for i in range(features.shape[0])], dim=0)
    finally:
        if device.type == 'cuda':
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        transformer.to(device)


class SamRuntime:
    def __init__(self, config):
        from sam_audio import SAMAudio, SAMAudioProcessor
        self.config = dict(config)
        self.device = config['device']
        self.judge_device = config['judge_device']
        self.predict_spans = config.get('predict_spans', True)
        self.candidate_count = config.get('reranking_candidates', 8)
        if type(self.predict_spans) is not bool:
            raise ValueError('sam.predict_spans must be boolean')
        if type(self.candidate_count) is not int or self.candidate_count < 1:
            raise ValueError('sam.reranking_candidates must be a positive integer')
        span = config['span_checkpoint'] if self.predict_spans else None
        # These loaders fail explicitly if assets are missing; never fall back to one candidate.
        self.processor = SAMAudioProcessor.from_pretrained(config['checkpoint'])
        self.model = SAMAudio.from_pretrained(
            config['checkpoint'], **sam_overrides(config['checkpoint'], config['t5_path'], span)
        ).eval().float().cpu()
        self.model.requires_grad_(False)
        self.model.audio_codec.decode = partial(
            decode_sequentially, self.model.audio_codec.decode, transformer=self.model.transformer)
        self.clap = None
        self.judge = None

    def preload(self):
        """Load ranker weights once on CPU; preserve staged GPU placement."""
        import torch
        from speech_agent.models.sam.judge import load_sam_judge
        if self.clap is None:
            self.clap = load_clap_ranker(self.config['clap_checkpoint']).eval()
            self.clap.requires_grad_(False)
        if self.judge is None:
            self.judge = load_sam_judge(self.config['repo'])(
                checkpoint=self.config['judge_checkpoint'], device=torch.device('cpu')).eval()
            self.judge.requires_grad_(False)

    def _release(self):
        import torch
        for device in {self.device, self.judge_device}:
            if str(device).startswith('cuda'):
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()

    def _predict_anchors(self, waveform, description, seed):
        """Batch remains on CPU for upstream's anchor-index construction."""
        import torch
        if not self.predict_spans:
            return None
        seed_all(seed)
        self.model.audio_codec.to(self.device)
        self.model.span_predictor.to(self.device)
        try:
            with torch.inference_mode():
                batch = self.processor(audios=[waveform], descriptions=[description])
                features = self.model._get_audio_features(batch.audios.to(self.device))
                batch = self.model.predict_spans(batch, features, batch.audio_pad_mask.to(self.device))
                anchors = json.loads(json.dumps(batch.anchors[0]))
                del features
                return anchors
        finally:
            self.model.cpu()
            self._release()

    def _generate_candidate(self, waveform, description, anchors, seed):
        """Also used by offline reference tests; returns official paired streams."""
        import torch
        for name, module in self.model.named_children():
            if name not in {'vision_encoder', 'span_predictor', 'visual_ranker', 'text_ranker'}:
                module.to(self.device)
        seed_all(seed)
        with torch.inference_mode():
            batch = self.processor(audios=[waveform], descriptions=[description],
                                   anchors=None if anchors is None else [anchors]).to(self.device)
            # Spans were already predicted once above; each call generates exactly one candidate.
            result = self.model.separate(batch, predict_spans=False, reranking_candidates=1)
            return result.target[0].flatten().cpu(), result.residual[0].flatten().cpu()

    def _score_candidates(self, waveform, description, records, sample_rate):
        import soundfile as sf
        import torch
        self.preload()
        self.clap.to(self.judge_device)
        try:
            with torch.inference_mode():
                for record in records:
                    seed_all(record['clap_seed'])
                    data, sr = sf.read(record['target_path'], dtype='float32')
                    assert sr == sample_rate
                    score = self.clap(extracted_audio=[torch.from_numpy(data).unsqueeze(0).to(self.judge_device)],
                                      descriptions=[description], sample_rate=sample_rate)
                    if score.numel() != 1 or not torch.isfinite(score).all():
                        raise ValueError('CLAP must return one finite score per candidate')
                    record['clap_score'] = float(score.item())
        finally:
            self.clap.cpu()
            self._release()
        self.judge.to(self.judge_device)
        self.judge.device = torch.device(self.judge_device)
        try:
            with torch.inference_mode():
                for record in records:
                    data, sr = sf.read(record['target_path'], dtype='float32')
                    assert sr == sample_rate
                    record['scores'] = self.judge(input_wavs=[waveform.flatten()],
                        target_wavs=[torch.from_numpy(data)], descriptions=[description],
                        target_wavs_sample_rate=sample_rate)
                    if not all(math.isfinite(float(v)) for values in record['scores'].values() for v in values):
                        raise ValueError('SAM Judge returned nonfinite scores')
        finally:
            self.judge.cpu()
            self._release()

    def separate(self, request):
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        source, source_rate = sf.read(request['source_path'], always_2d=True, dtype='float32')
        if not source.size or not np.isfinite(source).all():
            raise ValueError('Source audio must be nonempty and finite')
        waveform = torch.from_numpy(source.mean(axis=1)).unsqueeze(0)
        sample_rate = int(self.processor.audio_sampling_rate)
        if source_rate != sample_rate:
            waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
        frames = waveform.shape[-1]
        description = request['description']
        seeds = request_seeds(request['seed'], self.candidate_count)
        directory = Path(request['output_dir'])
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        try:
            anchors = self._predict_anchors(waveform, description, seeds['span'])
            for i, seed in enumerate(seeds['generate']):
                target, residual = self._generate_candidate(waveform, description, anchors, seed)
                saved = save_candidate(target, residual, sample_rate, frames, directory / f'candidate-{i:02d}')
                records.append(dict(index=i, seed=seed, clap_seed=seeds['clap'][i], **saved))
                del target, residual
        finally:
            self.model.cpu()
            self._release()
        self._score_candidates(waveform, description, records, sample_rate)
        selected = select_candidate(records)
        target, _ = sf.read(selected['target_path'], dtype='float32')
        residual, _ = sf.read(selected['residual_path'], dtype='float32')
        difference = target + residual - waveform.flatten().numpy()
        metadata = dict(engine='SAM-Audio', checkpoint=self.config['checkpoint'], seed=int(request['seed']),
            sample_rate=sample_rate, description=description, predict_spans=self.predict_spans,
            spans=anchors, span_seed=seeds['span'] if self.predict_spans else None,
            candidates=self.candidate_count, candidate_records=records, selected_candidate=selected['index'],
            ranker_weights={'clap': 5.0, 'judge': 1.0}, candidate_execution='sequential',
            codec_decode_batch_size=1, trimmed_model_padding_frames=selected['trimmed_model_padding_frames'],
            reconstruction_rmse=float(np.sqrt(np.mean(difference**2))), input_channels=int(source.shape[1]),
            output_channels=1, scores_role='target')
        # Full trace remains beside candidates even after assets are imported into the project.
        trace_path = save_trace(metadata, directory)
        return {'target_path': selected['target_path'], 'residual_path': selected['residual_path'],
                'scores': selected['scores'], 'metadata': metadata, 'trace_path': trace_path}
