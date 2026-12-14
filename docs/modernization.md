# Checking the Krea 2 installation

The standard, scoped and HNDL paths verify the installed shared core against their source locks. They then compare the ParticleGAN package with the 0.18.1 receipt in that verified core. A matching version alone is insufficient. If the check fails, reinstall the matching packages in a clean environment. Keep the original environment for a FULL resume.

## Optional HNDL wheel

This candidate uses HNDL 0.19.1 with HyperGAN 2.6.0 at `872f00cf`. Build HyperGAN from its clean Git checkout so the wheel records its exact commit. Use a separate Python 3.12 environment for this candidate. It installs the same distribution name as the standard product and exposes the `krea2-hndl` backend. From the repository root, build the wheel and run the installed-package checks.

```sh
python -m pip install 'setuptools>=84.2.1' wheel
work=$(mktemp -d)
python scripts/build_hndl_candidate.py --output "$work"
wheel=$(find "$work" -name '*.whl' -print)
python -m pip install "${wheel}[native,test]"
python -m pip check
python -I scripts/check_install.py --profile hypergan-hndl --native
cp tests/test_hndl_candidate.py "$work/"
python -I -m pytest -q "$work/test_hndl_candidate.py"
```

Copying the test outside the checkout keeps the repository’s pytest import path and local package metadata from hiding the installed wheel. The CPU tests cover reduced models, resume and RAW inference. Two additional checks require the archived packets identified in the test file.

## Earlier Krea 2 modernization

See the [archived record](https://github.com/HyperGAN/krea2-particle-sliders/blob/cf8a452bd55588598a2d538aadc5dc13aa654656/docs/modernization.md) for the original source, instructions and results.
