# Installation

## Install from PyPI

```console
$ python -m pip install lauelab
```

The wheel supports Linux x86-64 with glibc 2.28 or later. It contains the native indexing and reconstruction library, four CPU programs, HDF5 and the GCC OpenMP runtime. Pip installs the Python dependencies. The release matrix covers CPython 3.12 through 3.14. Later Python releases require compatible dependencies and release testing.

Check the installed distribution version with `python -c "import lauelab; print(lauelab.__version__)"`. See [Verify the installation](#verify-the-installation) to check the native files.

When there is no compatible wheel, pip attempts to build the source distribution. This requires the toolchain below. The CMake build supports Linux x86-64 only and reports a platform error on other systems. For development or a custom Linux build, use the conda environment supplied in the repository.

## Native dependencies

The build needs these tools and libraries:

| Dependency | Purpose |
| --- | --- |
| GCC with C99 support | Compiles all native code |
| CMake 3.24 or later and Ninja | Build system (pip installs them from PyPI when they are absent) |
| HDF5 1.14 with headers and `h5cc` | Peak search and reconstruction |
| zlib with headers | HDF5 compression |
| OpenMP (part of GCC) | CPU reconstruction |
| `patchelf` | Normalizes library search paths in the installed files (pip installs it from PyPI) |

Other minor versions of HDF5 can work, but the tests run against the version above.

Running the complete native memory regression test also requires Valgrind and a C compiler available as `cc`. Both are included in `environment.yml`; on Debian or Ubuntu install `valgrind` alongside `build-essential`.

CUDA is not required. See [GPU reconstruction](#gpu-reconstruction).

## Build from source with conda

Use this path for development and installations that need local native libraries. `environment.yml` provides the compiler and native libraries from conda-forge. Build, install, and run `lauelab` in this environment so the native programs can load the same HDF5 libraries.

1. Clone the repository:

   ```console
   $ git clone https://github.com/AdvancedPhotonSource/lauelab.git
   $ cd lauelab
   ```

2. Create and activate the environment:

   ```console
   $ conda env create -f environment.yml
   $ conda activate laue-analysis
   ```

3. Install the package:

   ```console
   $ python -m pip install .
   ```

## Using lauelab in Jupyter

The maintained Conda environment includes JupyterLab, IPython kernel support, and the `nbformat` package that Plotly uses for notebook display. Register the environment as a named kernel:

```console
$ conda activate laue-analysis
$ python -m ipykernel install --user --name laue-analysis --display-name "Python (laue-analysis)"
$ jupyter lab
```

Select `Python (laue-analysis)` in JupyterLab. Plotly figures display inline when you call `figure.show()`. The custom Matplotlib example in the [visualization guide](guides/visualization.md) requires `matplotlib`, which the maintained environment also includes.

## Build from source in a virtual environment

Use this path on a Linux system that already provides the native dependencies, for example through the distribution package manager or HPC environment modules.

1. Install the native dependencies. On Debian or Ubuntu:

   ```console
   $ sudo apt-get install build-essential libhdf5-dev zlib1g-dev valgrind
   ```

2. Create and activate a virtual environment:

   ```console
   $ python -m venv .venv
   $ source .venv/bin/activate
   ```

3. Install the package:

   ```console
   $ python -m pip install .
   ```

Do not run `pip` with `sudo`.

The installed programs find HDF5, zlib and the GCC OpenMP library (`libgomp`) through the dynamic loader's search path. If environment modules or another non-system prefix provides the libraries, add its library directory to `LD_LIBRARY_PATH` at run time. A virtual environment does not inherit access to libraries from a separate Conda environment. Do not move a wheel built in one environment into another environment unless the target provides compatible native libraries.

## Verify the installation

Run these commands after installation.

1. Check the Python package:

   ```console
   $ python -c "from lauelab.indexing import Indexer, index_frame; print('import ok')"
   import ok
   ```

2. Check that the native indexing library loads:

   ```console
   $ python -c "from lauelab.indexing._liblaue import get_library; get_library(); print('native indexing ok')"
   native indexing ok
   ```

3. Check that the CPU reconstruction program runs:

   ```console
   $ python -c "from lauelab.reconstruct import find_executable; print(find_executable())"
   ```

The second command loads a private module only as an installation check. Do not use `_liblaue` as an application API.

## What the build produces

A source installation builds all of these:

| Component | Location in the installed package | Required |
| --- | --- | --- |
| `liblaue.so` | `lauelab/indexing/bin/` | Yes. The in-process indexing API needs it. |
| `peaksearch`, `pix2qs`, `euler` | `lauelab/indexing/bin/` | Yes. Used by the LaueGo compatibility functions. |
| `reconstructN_cpu` | `lauelab/reconstruct/bin/` | Yes. Used by `reconstruct()`. |

The package includes the in-process indexing API and the supported LaueGo subprocess interfaces and command-line programs. The build stops with an error when a required dependency is missing or a component fails to compile. It does not install a partial package.

Native code is compiled for the generic x86-64 baseline with SSE2. The same installed files run on any x86-64 Linux machine that has compatible HDF5, zlib and `libgomp` libraries.

(gpu-reconstruction)=

## GPU reconstruction

CPU reconstruction is the supported path. The package does not build or distribute the CUDA reconstruction program, and it does not detect CUDA during installation. `reconstruct_gpu()` can run an externally installed `reconstructN_gpu` executable from `PATH`. It raises `FileNotFoundError` when the executable is unavailable.

The source distribution and repository include the CUDA source and a stand-alone Makefile in `src/lauelab/reconstruct/source/recon_gpu/`. This build is not part of the maintained package installation. Unlike the package, it still needs GSL with headers, which `environment.yml` does not install; add it with `conda install -c conda-forge gsl`.

## Troubleshooting

**The build reports that HDF5 was not found.** Install the development package that provides the HDF5 headers and `h5cc`, then run `pip install .` again. In a conda environment, confirm that the environment is active.

**The build reports that `patchelf` is required.** This appears only with `pip install --no-build-isolation`. Install `patchelf` into the environment (`pip install patchelf` or `conda install -c conda-forge patchelf`).

**`liblaue.so` or a native program fails to load with "cannot open shared object file".** The dynamic loader cannot find `libgomp` (needed by `liblaue.so` and `reconstructN_cpu`) or `libhdf5` (needed by `peaksearch` and `reconstructN_cpu`). Activate the environment that provides them, or add their directory to `LD_LIBRARY_PATH`.

**`reconstructN_gpu` is not found.** GPU reconstruction is not built by the package. See [GPU reconstruction](#gpu-reconstruction).

## Report a problem

Open an issue in the [lauelab repository](https://github.com/AdvancedPhotonSource/lauelab/issues). Include:

- The `lauelab` version or Git commit
- Operating system, Python version, and whether you used conda or a virtual environment
- The installation command
- The complete compiler, CMake, or linker error

Remove sample names, user names, local paths, and other sensitive experiment metadata before posting logs.
