import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from threading import Barrier, Thread
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import soundfile as sf

from speech_agent.perception import expert_service


def test_two_reviews_use_their_own_model_and_generation_settings(monkeypatch):
    active = Barrier(2, timeout=5)
    records = []

    def load(root, *, worker):
        def infer(wav, prompt, *, request_id, generation):
            sample = int(wav[0])
            assert f"case {sample}" in prompt
            assert generation == dict(max_new_tokens=sample * 100, temperature=0.5 * sample, top_k=sample, top_p=0.9)
            records.append((worker, request_id, sample))
            active.wait()
            if sample == 2:
                return "<think>unfinished", "length"
            return f"audio {sample}", "stop"
        return 16000, infer

    monkeypatch.setattr(expert_service, "load_expert", load)
    config = dict(port=0, expert="moss", model_path="unused")
    with expert_service.review_server(config, 2) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def request(sample):
            audio = io.BytesIO()
            sf.write(audio, np.full(240, sample, dtype=np.float32), 16000, subtype="FLOAT", format="WAV")
            body = dict(expert="moss", audio=dict(candidate=base64.b64encode(audio.getvalue()).decode()),
                        question=f"Describe case {sample}.", criteria=[],
                        generation=dict(max_new_tokens=100 * sample, temperature=0.5 * sample, top_p=0.9, top_k=sample))
            url = f"http://127.0.0.1:{server.server_address[1]}/review"
            with build_opener(ProxyHandler({})).open(Request(url, data=json.dumps(body).encode()), timeout=10) as resp:
                return resp.headers["X-Request-ID"], json.load(resp)
        try:
            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(request, [1, 2]))
        finally:
            server.shutdown()
            thread.join()
    assert sorted(worker for worker, _, _ in records) == [0, 1]
    for sample, (request_id, body) in enumerate(results, 1):
        assert (request_id, sample) in [(rid, value) for _, rid, value in records]
        if sample == 1:
            assert body == dict(expert="moss", description="audio 1")
        else:
            assert body["expert"] == "moss" and body["description"] == ""
            assert body["raw_text"] == "<think>unfinished" and body["finish_reason"] == "length"
            assert body["status"] == "incomplete"
