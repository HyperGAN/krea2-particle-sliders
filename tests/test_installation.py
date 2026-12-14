"""Installer/source-cohort compatibility guards; no model allocation."""
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlparse
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _history(*commits):
    # CI checks out one commit; fetch exactly the recorded commits when absent.
    missing = [c for c in commits if subprocess.run(['git', 'cat-file', '-e', c + '^{commit}'],
                                                    cwd=ROOT, capture_output=True).returncode]
    if missing:
        subprocess.run(['git', 'fetch', '-q', '--no-tags', '--depth=1', 'origin', *missing],
                       cwd=ROOT, check=True)


def test_original_dependency_only_installer_preserved():
    _history('afc226f4710db5e4fe9379f22606cd5ccb8ee917', 'f737a5cfbf48a01907125ebc3b5164b1f44291c5')
    original = subprocess.check_output(['git', 'show',
        'afc226f4710db5e4fe9379f22606cd5ccb8ee917:requirements.txt'], cwd=ROOT)
    archived = subprocess.check_output(['git', 'show',
        'f737a5cfbf48a01907125ebc3b5164b1f44291c5:requirements-legacy.txt'], cwd=ROOT)
    assert archived == original
    assert not (ROOT / 'requirements-legacy.txt').exists()


def test_canonical_and_candidate_runtime_locks():
    lock = json.loads((ROOT / 'krea2/shared.lock.json').read_text())
    default = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    candidate = tomllib.loads((ROOT / 'profiles/hypergan-hndl/pyproject.toml').read_text())
    assert default['project']['version'] == '0.3.1'
    assert lock['schema'] == 'krea2-shared-api-v3'
    assert lock['version'] == '0.18.1' and lock['particlegan'] == '0.18.1'
    assert lock['commit'] == '9e3a89867cf98109c0cc8e8ef7800449697bfdd9'
    assert 'particle_sliders/LICENSE' in lock['sources']
    assert 'particle_sliders/engine_release.json' in lock['sources']
    assert 'particle_sliders/adaptive_steering.py' in lock['sources']
    scoped = json.loads((ROOT / 'krea2/scoped/shared.lock.json').read_text())
    assert scoped == lock
    candidate_lock = json.loads((ROOT / 'krea2_hndl/core.lock.json').read_text())
    for key in ('commit', 'version', 'particlegan', 'reference_wheel_sha256', 'sources'):
        assert candidate_lock[key] == lock[key]
    for project in (default, candidate):
        dependencies = project['project']['dependencies']
        assert lock['commit'] in dependencies[0]
        assert f"particlegan=={lock['particlegan']}" in dependencies
    builder = json.loads((ROOT / 'krea2_hndl/fibo_hndl_sources.json').read_text())
    assert builder['particlegan_version'] == lock['particlegan']
    assert builder['hndl_version'] == '0.19.1'
    dependencies = candidate['project']['dependencies']
    assert f"hndl=={builder['hndl_version']}" in dependencies
    assert f"hypergan @ git+{builder['hypergan_repository']}.git@{builder['hypergan_commit']}" in dependencies


def test_inspection_checks_installed_distribution(tmp_path):
    result = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/check_install.py')],
        cwd=tmp_path, text=True, capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report['status'] == 'passed'
    assert report['shared']['version'] == '0.18.1'
    assert report['shared']['particlegan'] == '0.18.1'
    assert report['cuda_initialized'] is False
    origin = Path(report['origins']['krea2']).resolve()
    if report['installation']['editable']:
        source = Path(unquote(urlparse(report['installation']['direct_url']).path)).resolve()
        assert origin.is_relative_to(source / 'krea2')
    else:
        assert not origin.is_relative_to(ROOT / 'krea2')


def test_unknown_native_profile_rejected_before_loading():
    from krea2.cuda_train import CudaUNI
    with pytest.raises(ValueError, match='unknown Krea2 runtime profile'):
        CudaUNI(None, [], None, runtime_profile='unqualified')


def test_canonical_admission_checks_data_and_official_pg(monkeypatch):
    import particle_sliders
    import particle_sliders.engine as pg
    from krea2.shared import validate_shared_runtime
    data = Path(particle_sliders.__file__).with_name('engine_release.json').resolve()
    original = Path.read_bytes
    with monkeypatch.context() as changed:
        changed.setattr(Path, 'read_bytes', lambda path: b'drift' if path.resolve() == data else original(path))
        with pytest.raises(RuntimeError, match='shared API source differs'):
            validate_shared_runtime()
    def reject(*args, **kwargs):
        raise RuntimeError('official PG source drift')
    monkeypatch.setattr(pg, 'validate_engine_domain', reject)
    with pytest.raises(RuntimeError, match='official PG source drift'):
        validate_shared_runtime()


@pytest.mark.parametrize('validator', ['validate_shared_runtime', 'validate_scoped_runtime'])
def test_installed_pg_policy_bytes_must_match_the_release_receipt(monkeypatch, validator):
    import particlegan
    from krea2 import shared

    policy = Path(particlegan.__file__).with_name('policy.py').resolve()
    original = Path.read_bytes

    def drifted(path):
        data = original(path)
        return data + b'\n# source drift\n' if path == policy else data

    monkeypatch.setattr(Path, 'read_bytes', drifted)
    with pytest.raises(RuntimeError, match='ParticleGAN sources differ'):
        getattr(shared, validator)()


def test_supported_discovery_keeps_subpackages_and_excludes_candidate(tmp_path):
    from setuptools import find_namespace_packages
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['setuptools']['packages']['find']
    for name in ('krea2/subpackage', 'krea2_hndl'):
        path = tmp_path / name
        path.mkdir(parents=True)
        (path / '__init__.py').write_text('')
    packages = find_namespace_packages(str(tmp_path), include=config['include'])
    assert set(packages) == {'krea2', 'krea2.subpackage'}
    actual = find_namespace_packages(str(ROOT), include=config['include'])
    assert 'krea2' in actual and 'krea2_hndl' not in actual


def test_candidate_installer_refuses_existing_product(tmp_path):
    # A fresh virtual environment that still sees this environment's installed product,
    # whether or not the suite itself runs inside a virtual environment.
    import sysconfig
    import venv
    env = tmp_path / 'venv'
    venv.create(env, with_pip=False)
    python = env / 'bin' / 'python'
    purelib = subprocess.check_output([str(python), '-I', '-c',
        'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()
    Path(purelib, 'inherit.pth').write_text(
        f'import site; site.addsitedir({sysconfig.get_paths()["purelib"]!r})\n')
    result = subprocess.run([str(python), '-I', str(ROOT / 'scripts/install_hndl_candidate.py'),
                             '--check-only'], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2
    assert 'already installed' in result.stderr


def test_candidate_installer_refuses_non_venv_with_intended_error(tmp_path):
    # Execute the actual base interpreter rather than failing in the current venv.
    base_python = getattr(sys, '_base_executable', sys.executable)
    result = subprocess.run([base_python, '-I', str(ROOT / 'scripts/install_hndl_candidate.py'),
                             '--check-only'], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2
    assert 'error: create a fresh virtual environment for the candidate' in result.stderr
    assert 'already installed' not in result.stderr


def test_candidate_builder_rejects_wrong_core_artifact(tmp_path):
    wheel = tmp_path / 'wrong.whl'
    wheel.write_bytes(b'not the recorded core wheel')
    output = tmp_path / 'output'
    result = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/build_hndl_candidate.py'),
        '--output', str(output), '--core-wheel', str(wheel)], text=True, capture_output=True)
    assert result.returncode == 2
    assert 'reference wheel SHA256' in result.stderr
    assert not output.exists()
