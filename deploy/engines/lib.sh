#!/bin/sh
# Shared by build-artifact-*.sh (sourced). An engine artifact is <id>-<version>-linux-x64.tar.gz: the engine folder
# as the brain wants it under /engines/<id>/<version>, engine.yaml at its root, plus <artifact>.sha256.

# manifest_field <engine.yaml> <key>: top-level scalar of the manifest.
manifest_field() {
  sed -n "s/^$2: *\([^ #]*\).*/\1/p" "$1" | head -n 1
}

# package_artifact <stage dir> <out dir>: tar.gz and sha256 of a staged engine folder.
package_artifact() {
  stage=$1; out=$2
  id=$(manifest_field "$stage/engine.yaml" id)
  version=$(manifest_field "$stage/engine.yaml" version)
  [ -n "$id" ] && [ -n "$version" ] || { echo "no id/version in $stage/engine.yaml" >&2; exit 1; }
  mkdir -p "$out"
  file="$out/$id-$version-linux-x64.tar.gz"
  tar --owner=0 --group=0 --numeric-owner -C "$stage" -czf "$file" .
  (cd "$out" && sha256sum "$(basename "$file")" > "$(basename "$file").sha256")
  echo "artifact: $file"
  cat "$file.sha256"
}

# repo_root: the repository, from the location of the sourcing script.
repo_root() {
  CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P
}
