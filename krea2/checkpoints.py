"""On-disk identity of a complete Krea2 GAN checkpoint."""
import hashlib
import json
from pathlib import Path
import re


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_checkpoint(path):
    path = Path(path)
    sidecar = path / 'adapter_identity.json'
    data = json.loads(sidecar.read_text())
    if data.get('schema') not in ('krea2-gan-adapter-v1', 'krea2-gan-adapter-paired-v1') or not isinstance(data.get('model_identity'), dict):
        raise ValueError('invalid GAN adapter provenance')
    checksums = data.get('files')
    native = data.get('native_weights')
    if (not isinstance(native, str) or Path(native).name != native or
            not native.endswith('.safetensors') or native == 'adapter_model.safetensors'):
        raise ValueError('invalid native adapter artifact name')
    required = {'training_state.pt', 'gan_adapter.pt', native}
    if data['schema'] == 'krea2-gan-adapter-v1':
        required.update(('adapter_model.safetensors', 'adapter_config.json'))
    actual = {p.name for p in path.iterdir() if p.is_file() and p.name != sidecar.name}
    if not isinstance(checksums, dict) or not required <= set(checksums) or set(checksums) != actual:
        raise ValueError('adapter receipt must cover exactly every checkpoint artifact')
    for name, checksum in checksums.items():
        if (Path(name).name != name or not isinstance(checksum, str) or
                re.fullmatch(r'[0-9a-f]{64}', checksum) is None or file_digest(path / name) != checksum):
            raise ValueError('loaded adapter checksum differs')
    step = data.get('completed_steps')
    if type(step) is not int or step < 1:
        raise ValueError('invalid loaded adapter training step')
    return data
