"""Check imported installed API bytes against the reviewed product dependency."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path


def validate_shared_runtime():
    return _validate(Path(__file__).with_name('shared.lock.json'))


def validate_scoped_runtime():
    return _validate(Path(__file__).with_name('scoped') / 'shared.lock.json')


def _validate(lock_path):
    import particle_sliders
    lock = json.loads(lock_path.read_text())
    if lock['schema'] != 'krea2-shared-api-v3':
        raise RuntimeError('Krea2 requires its complete shared source/data closure lock')
    if (version('particle-sliders-core') != lock['version'] or
            version('particlegan') != lock['particlegan']):
        raise RuntimeError('install the exact shared core and ParticleGAN from requirements.txt')
    root = Path(particle_sliders.__file__).resolve().parent.parent
    # Check every Git-verified package file, including data/licenses and the
    # compatibility namespace; compiled interpreter caches are not sources.
    actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for package in ('particle_sliders', 'concept_slider_core')
              for p in sorted((root / package).rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo')}
    if actual != lock['sources']:
        raise RuntimeError(f'imported shared API source differs from {lock_path}')
    pg = verified_engine_domain(root, lock['particlegan'])
    return dict(distribution=lock['distribution'], version=lock['version'],
                commit=lock['commit'], particlegan=lock['particlegan'],
                pg_sources_sha256=pg['pg_sources_sha256'],
                source_sha256=hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest())


def verified_engine_domain(root, version):
    """Check the approved installation before asking the core to validate field geometry."""
    from hypergan import backend

    # This receipt is part of the core files already matched to the product lock.
    # HyperGAN uses package-prefixed paths and a compact JSON digest.
    receipt = json.loads((root / 'particle_sliders/engine_release.json').read_text())
    if receipt['version'] != version:
        raise RuntimeError('ParticleGAN release does not match the Krea2 core lock')
    files = {'particlegan/' + path: digest for path, digest in receipt['python_sources'].items()}
    payload = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    try:
        backend.verify_source(version=version, sha256=hashlib.sha256(payload).hexdigest())
    except (ValueError, OSError) as exc:
        raise RuntimeError('ParticleGAN sources differ from the approved release') from exc

    from particle_sliders.engine import validate_engine_domain
    return validate_engine_domain((1, 1, 1, 1, 1), response_domain='continuous_field')
