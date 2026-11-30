#!/usr/bin/env bash
set -euo pipefail
prefix=${1:?provide the absolute HDF5 install prefix}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
curl --fail --location --retry 3 -o source.tar.gz \
  https://github.com/HDFGroup/hdf5/releases/download/hdf5_1.14.6/hdf5-1.14.6.tar.gz
echo 'e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b  source.tar.gz' | sha256sum -c -
tar xf source.tar.gz
cmake -S hdf5-1.14.6 -B build -G Ninja -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DHDF5_INSTALL_LIB_DIR=lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DBUILD_STATIC_LIBS=OFF -DBUILD_TESTING=OFF -DHDF5_BUILD_TOOLS=OFF \
  -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_UTILS=OFF -DHDF5_BUILD_HL_LIB=ON \
  -DHDF5_ENABLE_Z_LIB_SUPPORT=ON -DHDF5_ENABLE_SZIP_SUPPORT=OFF \
  -DHDF5_ENABLE_PARALLEL=OFF -DHDF5_ENABLE_ROS3_VFD=OFF -DHDF5_ENABLE_HDFS=OFF
cmake --build build --parallel 8
cmake --install build --strip
install -m 644 -D hdf5-1.14.6/COPYING "$prefix/licenses/HDF5.txt"
install -m 644 hdf5-1.14.6/COPYING_LBNL_HDF5 "$prefix/licenses/HDF5-LBNL.txt"
