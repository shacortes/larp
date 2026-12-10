#!/bin/sh
# Builds the reproducer. Touches no GPU: it only compiles.
set -e
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.3 rq.comp -o rq1.spv
glslangValidator -V --target-env vulkan1.3 -DTWO_QUERIES rq.comp -o rq2.spv
cc -O2 -Wall -o jay-rq-repro main.c $(pkg-config --cflags --libs vulkan)
echo "built: $(pwd)/jay-rq-repro"
