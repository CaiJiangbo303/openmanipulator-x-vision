#!/bin/bash
P="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
exec env -i HOME="$HOME" USER="$(id -un)" PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8 TERM="${TERM:-xterm}" DISPLAY="${DISPLAY:-}" WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-}" XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" /bin/bash --noprofile --rcfile "$P/v1_runtime/env.sh" -i
