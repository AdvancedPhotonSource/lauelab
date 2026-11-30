# lauelab

Python and native tools for Laue diffraction analysis at APS beamline 34-ID-E. The package supports indexing, wire-scan reconstruction, simulation, orientation analysis, deviatoric lattice strain, and interactive visualization.

Built on [LaueGo](https://github.com/34IDE/LaueGo), developed by Jon Z. Tischler and collaborators. See [acknowledgments and citations](https://advancedphotonsource.github.io/lauelab/acknowledgments.html).

`lauelab` is alpha software under active development. Public behavior can change before a stable release.

Read the [documentation](https://advancedphotonsource.github.io/lauelab/) for installation requirements, indexing workflows, concepts, and API details.

## Install

```bash
pip install lauelab
```

The Linux x86-64 wheel requires glibc 2.28 or later. The release matrix covers Python 3.12 through 3.14. See the [installation guide](https://advancedphotonsource.github.io/lauelab/installation.html) for source builds and native requirements.

## Index a frame

```python
from lauelab.indexing import index_frame

result = index_frame(
    "frame.h5",
    geometry="geometry.xml",
    crystal="crystal.xml",
)

print(result.n_peaks, result.n_indexed, result.n_patterns)
```

Use `Indexer` to reuse one geometry and crystal configuration across frames. The subprocess-based `lauego()` function remains available for existing LaueGo workflows.


## Test

```bash
python -m pytest
```
