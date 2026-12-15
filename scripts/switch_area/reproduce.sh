#!/bin/sh
# Run from anywhere with the path to the OpenROAD Nangate45 lib directory.
# Library licensing and provenance stay with the original provider.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
libs=${1:?Supply the directory containing the three Liberty files}
tool=${YOSYS:-yosys}
work=$(mktemp -d)
cp "$src"/lane.v "$src"/gates.v "$src"/lane.ys "$src"/libraries.sha256 "$work/"
for file in NangateOpenCellLibrary_typical.lib fakeram45_1024x32.lib fakeram45_128x256.lib
do
    cp "$libs/$file" "$work/"
done
cd "$work"
shasum -a 256 -c libraries.sha256
"$tool" -s lane.ys > synthesis.log
grep -A19 '^5. Printing statistics' synthesis.log
grep -m 1 'area *:' fakeram45_1024x32.lib
grep -m 1 'area *:' fakeram45_128x256.lib
printf 'Synthesis files saved in %s\n' "$work"
