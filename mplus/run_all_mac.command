#!/bin/bash
# Runs every .inp file in this folder with Mplus (Mac).
# Edit MPLUS if Mplus is installed somewhere else.
MPLUS="/Applications/Mplus/mplus"
cd "$(dirname "$0")"
for f in *.inp; do echo "Running $f"; "$MPLUS" "$f"; done
echo "All runs finished."
