#!/bin/bash
# Run the test suite from the repository root.
cd "$(dirname "$0")" && python3 -m pytest "$@"
