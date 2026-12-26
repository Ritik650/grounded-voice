#!/usr/bin/env bash
# Put the page and the recording together as a static site: bash scripts/build_demo.sh _site
set -euo pipefail
cd "$(dirname "$0")/.."
site=${1:-_site}
mkdir -p "$site/static"
sed 's|<meta name="recording" content="">|<meta name="recording" content="demo/">|' frontend/index.html > "$site/index.html"
grep -q 'name="recording" content="demo/"' "$site/index.html"
cp -r frontend/fonts frontend/replay.js "$site/static/"
cp -r demo "$site/"
