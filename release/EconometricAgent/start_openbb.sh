#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
ECON_OPENBB=1 exec bash start_web.sh
