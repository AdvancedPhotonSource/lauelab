# Release to PyPI

## Configure publishing once

Create separate maintainer accounts on PyPI and TestPyPI and enable two-factor authentication. In each account's Publishing settings, add a pending GitHub publisher for the first release. For an existing project, use the project's Publishing settings.

| Field | PyPI | TestPyPI |
| --- | --- | --- |
| Project name | `lauelab` | `lauelab` |
| Owner | `AdvancedPhotonSource` | `AdvancedPhotonSource` |
| Repository | `lauelab` | `lauelab` |
| Workflow filename | `release.yml` | `release.yml` |
| Environment | `pypi` | `testpypi` |

In the GitHub repository settings, enable Actions, allow the actions in the release workflows and create both environments. Add a required maintainer reviewer and restrict deployments to release tags matching `v*`. For manual TestPyPI rehearsals from the default branch, also allow the `main` branch in `testpypi`. Protect release tags with a tag ruleset restricted to maintainers. The publish job requests its own short-lived OIDC credential.

## Prepare and verify a release

1. Set the static project version in `pyproject.toml` (for example, `0.2.0rc1`). Set CMake's numeric project version to the same major, minor and patch numbers. Update `CHANGELOG.md`, review the changes and merge them. The native version stored in result files has a separate compatibility contract.
2. Tag the reviewed commit with the exact project version prefixed by `v`, for example `git tag -a v0.2.0rc1 -m v0.2.0rc1`, then `git push origin v0.2.0rc1`. The workflow checks the version, builds the sdist and wheel, runs the native tests in the build container, and installs the wheel on AlmaLinux 8 and 9 and Ubuntu 24.04, each with one of the supported Python versions.
3. Review all checks and approve the TestPyPI deployment. Download the candidate in a fresh environment, using TestPyPI only for lauelab. Install the downloaded wheel with its dependencies from the normal PyPI index:

   ```console
   $ python -m pip download --no-deps --only-binary=:all: -i https://test.pypi.org/simple lauelab==0.2.0rc1
   $ python -m pip install ./lauelab-0.2.0rc1-*.whl
   $ python -I .github/scripts/smoke_test.py
   ```

4. For the final release, remove the candidate suffix in `pyproject.toml`, finalize the changelog, review and merge. Tag the final commit (for example `v0.2.0`) and push the tag. Review the matrix, approve the PyPI deployment and check the files and README on PyPI. A manual workflow run always targets TestPyPI.
5. If publication fails, inspect the job log and check the files already present on the target index. If nothing uploaded, correct environment or publisher settings and rerun the failed job with the original artifacts. Published filenames cannot be reused. If a partial upload or a distribution defect requires new artifacts, prepare a new candidate or patch version and tag a new commit. For a defective final release, yank it on PyPI and record the replacement in the changelog.
