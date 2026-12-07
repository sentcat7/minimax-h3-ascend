#!/bin/bash
# `legacy910/` scripts hardcode /data/h3, the layout they were written against.
# Point that path at your install instead of rewriting ~150 references.
#
#   sudo H3_HOME=/opt/h3 ./launch/link-data-layout.sh
#
# Refuses to touch an existing real directory: if you already have /data/h3,
# use it as H3_HOME and skip this script.
set -eu
H3_HOME=${H3_HOME:-/opt/h3}
[ "$(id -u)" = 0 ] || { echo "run as root (needs to write /data)"; exit 1; }

if [ -e /data/h3 ] && [ ! -L /data/h3 ]; then
  echo "/data/h3 exists and is not a symlink; move it aside or set H3_HOME=/data/h3"
  exit 1
fi
mkdir -p /data
ln -sfn "$H3_HOME" /data/h3
echo "/data/h3 -> $(readlink /data/h3)"
