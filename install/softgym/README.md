# PassWater (SoftGym / PyFleX) environment

PassWater is the only simulator that cannot run in the main Python 3.11 environment. SoftGym's PyFleX module wraps
NVIDIA FleX, which ships only as prebuilt static libraries of the CUDA 9 era. They pin three things:

1. **The CUDA 9.2 runtime.** FleX launches kernels through the pre-CUDA-10 launch ABI and reads `cudaDeviceProp`
   with the CUDA 9 layout, so the module must link `libcudart.so.9.2`. The driver JIT-compiles FleX's PTX.
2. **Old glibc math symbols.** FleX references `__powf_finite`, removed in glibc 2.31. `libmathcompat.so`, built
   from `math_compat.c` (twelve one-line wrappers), is preloaded to provide them. Older glibc does not need it.
3. **Python 3.7**, the version SoftGym targets at this revision.

This environment only produces PassWater rollouts (stage 2 `collect.py` / `population.py` and the simulator side of
closed-loop planning); the main environment does everything else with them.

## Requirements

Linux x86_64, an NVIDIA GPU whose driver provides EGL (`libEGL_nvidia`), `gcc`/`g++`/`make`, and conda.
The paper data were made on Ubuntu 24.04 (glibc 2.39), GCC 13.3, NVIDIA H200. Building needs no GPU; stepping does.

## Build

All paths are relative to a working directory `$SG` of your choice. Keep it short: upstream PyFleX copies
`$SG/softgym/PyFlex` plus an asset name into 100-byte buffers, so that path must be at most 81 characters (a longer
one aborts at `pyflex.init` with "buffer overflow detected"). Start from a shell without an active conda environment
(leaked compiler flags such as `CXXFLAGS` break the pip step of `conda env create`).

```bash
export SG=$HOME/softgym_runtime REPO=/path/to/counterfactual-WM && mkdir -p $SG   # $SG/softgym/PyFlex: <= 81 chars

# 1. Python 3.7 environment with the PyFleX build tools and headers
conda env create -p $SG/env -f $REPO/install/softgym/environment.yml
conda activate $SG/env
cp -r $CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/usr/include/EGL $CONDA_PREFIX/include/
cp -P $CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/usr/lib64/libEGL.so* $CONDA_PREFIX/lib/

# 2. CUDA 9.2 runtime (conda-forge cudatoolkit 9.2.148, build h33e3169_13), in its own prefix
conda create -p $SG/cuda92 -y --override-channels -c conda-forge --no-deps cudatoolkit=9.2.148=h33e3169_13
#    sha256(lib/libcudart.so.9.2.148) = 72ec04ea6ea09db9df34012332da064f8547d0b30b0367131816cd6c4335a486

# 3. glibc finite-math shim
gcc -O2 -shared -fPIC -o $SG/libmathcompat.so $REPO/install/softgym/math_compat.c -lm

# 4. SoftGym at the paper revision (unmodified upstream)
git clone https://github.com/Xingyu-Lin/softgym $SG/softgym
git -C $SG/softgym checkout bb383f64cd488062587714abbae38f27ed9f2457

# 5. PyFleX. FindCUDA needs a toolkit root with nvcc and headers; its lib64 points at the 9.2 runtime.
export PYFLEXROOT=$SG/softgym/PyFlex
mkdir -p $SG/cuda_toolkit/bin
ln -s $CONDA_PREFIX/bin/nvcc $SG/cuda_toolkit/bin/nvcc
ln -s $CONDA_PREFIX/include  $SG/cuda_toolkit/include
ln -s $SG/cuda92/lib         $SG/cuda_toolkit/lib64
mkdir -p $PYFLEXROOT/bindings/build && cd $PYFLEXROOT/bindings/build
cmake -DPYBIND11_PYTHON_VERSION=3.7 -DPYTHON_EXECUTABLE=$CONDA_PREFIX/bin/python \
      -Dpybind11_DIR=$(pybind11-config --cmakedir) \
      -DCUDA_TOOLKIT_ROOT_DIR=$SG/cuda_toolkit -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF \
      -DCMAKE_BUILD_RPATH=$SG/cuda92/lib \
      "-DCMAKE_CXX_FLAGS=-idirafter $CONDA_PREFIX/include" \
      "-DCMAKE_MODULE_LINKER_FLAGS=-L$CONDA_PREFIX/lib" ..
make -j8
ldd pyflex*.so | grep -E "cudart|EGL|SDL"   # libcudart.so.9.2 must resolve into $SG/cuda92/lib
```

`-idirafter` keeps conda's headers behind the system glibc/libstdc++ headers. The CUDA 11.8 headers and nvcc are
used only by CMake's FindCUDA: there are no `.cu` sources, and the only CUDA library linked is the 9.2 runtime.

## Run

The environment is used through one launcher script, which the main environment finds in `CWM_SIM_PASSWATER`
(README, "Simulators"):

```bash
cat > $SG/python.sh <<EOF
#!/bin/bash
export PYFLEXROOT=$SG/softgym/PyFlex PYTHONPATH=$SG/softgym:$SG/softgym/PyFlex/bindings/build:$REPO
export LD_PRELOAD=$SG/libmathcompat.so
# System NVIDIA EGL first (Debian/Ubuntu path; use your distribution's), then conda, CUDA 9.2 and the bundled SDL2.
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$SG/env/lib:$SG/cuda92/lib:$SG/softgym/PyFlex/external/SDL2-2.0.4/lib/x64
export EGL_GPU=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec $SG/env/bin/python "\$@"
EOF
chmod +x $SG/python.sh
export CWM_SIM_PASSWATER=$SG/python.sh

cd $REPO
$CWM_SIM_PASSWATER experiments/2_data/collect.py passwater
$CWM_SIM_PASSWATER experiments/2_data/population.py passwater
```

Never put the main environment's site-packages on this `PYTHONPATH` (a Python 3.11 package fails to import under
3.7). To check that the build reproduces the first PassWater episodes of the paper's data:

```bash
$SG/env/bin/pip install pytest==7.4.4      # the last release for Python 3.7
$CWM_SIM_PASSWATER -m pytest -m sim tests/test_sims.py
```

The recipe was rebuilt from scratch in a clean shell: the pip set, the CUDA 9.2 runtime and the rebuilt `pyflex`
module's dynamic symbols match the build that produced the paper data.
