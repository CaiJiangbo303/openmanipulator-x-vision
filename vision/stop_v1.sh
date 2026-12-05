#!/bin/bash
set -e -o pipefail

P="$(cd "$(dirname "$0")" && pwd -P)"

exec env -i \
    HOME="$HOME" \
    USER="$(id -un)" \
    PATH=/usr/local/bin:/usr/bin:/bin \
    LANG=C.UTF-8 \
    bash --noprofile --norc -c '
        set -e
        source "$1/v1_runtime/env_with_raise.sh"
        exec python3 -B "$1/v1_runtime/stop_v1.py"
    ' bash "$P"
