#!/bin/sh
set -eu
cd "$(git rev-parse --show-toplevel)"
if [ "$(git branch --show-current)" != main ] || [ -n "$(git status --porcelain)" ]; then
  echo "Commit the rebuilt site on main before publishing." >&2
  exit 1
fi
test -f simulator/dist/.nojekyll
test -s simulator/dist/index.html
test -s simulator/dist/unseen.html
test -s simulator/dist/open/vision.onnx
site=$(git subtree split --prefix=simulator/dist main)
git push origin main
git push origin "$site:refs/heads/gh-pages"
