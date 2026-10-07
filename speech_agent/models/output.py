"""Store finite model output as a new immutable audio asset."""
from pathlib import Path
import uuid

def save_wave(wave, sample_rate, output_dir, label):
    import numpy as np
    import soundfile as sf

    if hasattr(wave, 'detach'):
        wave = wave.detach().float().cpu().numpy()
    array = np.asarray(wave, dtype=np.float32)
    if array.ndim == 2 and array.shape[0] <= 2:
        array = array.T
    if array.ndim not in (1, 2) or not array.size or not np.isfinite(array).all():
        raise ValueError('Engine returned empty or nonfinite audio')
    destination = Path(output_dir).resolve() / f'{label}-{uuid.uuid4().hex}.wav'
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting any existing asset even on UUID collision.
    with destination.open('xb') as stream:
        sf.write(stream, array, int(sample_rate), format='WAV', subtype='FLOAT')
    return str(destination)
