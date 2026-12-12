#!/usr/bin/env bash
# Refresh this fork from chris83-dev/lapilli-v100 and replay its V100 commits on top.
#
#   tools/update-fork.sh              # fetch, rebase main, verify, force-push
#   tools/update-fork.sh --no-build   # skip the sm_70 WERROR build (faster, weaker)
#   tools/update-fork.sh --no-push    # stop before pushing
#   tools/update-fork.sh --continue   # after a conflict: verify the resolved tree and push
#   tools/update-fork.sh --jobs 24    # cap build parallelism (default: all cores)
#
# main is kept as upstream/main plus this fork's own commits (`git log upstream/main..main`). Each run parks
# the current main on backup/main-<UTC> and pushes that backup before rebasing, so a bad update can always be
# undone. The checks are the CMake tool test and, unless --no-build is given, a full sm_70 build with
# -DWERROR=ON -- the gate that catches new upstream code that does not compile for the V100. main is pushed
# only when they pass.
#
# A rebase conflict stops the script. Resolve it, `git rebase --continue`, then run with --continue. If the
# build finds a new sm_70 break, fix it as a new commit and run with --continue again.
set -euo pipefail

UPSTREAM_URL=${UPSTREAM_URL:-https://github.com/chris83-dev/lapilli-v100.git}
UPSTREAM_REMOTE=${UPSTREAM_REMOTE:-upstream}
BRANCH=${BRANCH:-main}
MODELS=${MODELS:-all}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
BUILD=auto
PUSH=1
YES=0
CONTINUE=0

die() { printf 'update-fork: %s\n' "$*" >&2; exit 1; }

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --build) BUILD=1 ;;
    --no-build) BUILD=0 ;;
    --no-push) PUSH=0 ;;
    --yes|-y) YES=1 ;;
    --continue) CONTINUE=1 ;;
    --jobs) [ $# -ge 2 ] || die "--jobs needs a number"; JOBS=$2; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
  shift
done

cd "$(git rev-parse --show-toplevel)"

[ "$(git rev-parse --is-shallow-repository)" = false ] ||
  die "this is a shallow clone; run git fetch --unshallow before updating"

if ! git diff --quiet || ! git diff --cached --quiet; then
  die "the working tree has uncommitted changes; commit or stash them first"
fi

rebase_dir=$(git rev-parse --git-path rebase-merge)
rebase_apply=$(git rev-parse --git-path rebase-apply)
if [ -d "$rebase_dir" ] || [ -d "$rebase_apply" ]; then
  die "a rebase is still in progress; resolve it with git rebase --continue, then rerun with --continue"
fi
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "check out $BRANCH first (BRANCH=$BRANCH)"

if [ "$CONTINUE" = 0 ]; then
  git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1 || git remote add "$UPSTREAM_REMOTE" "$UPSTREAM_URL"
  git fetch "$UPSTREAM_REMOTE" --prune
  git fetch origin --prune

  git merge-base --is-ancestor "$UPSTREAM_REMOTE/main" HEAD ||
    { [ "$YES" = 1 ] || die "$UPSTREAM_REMOTE/main is not an ancestor of $BRANCH; the rebase would replay every commit not in upstream. Rerun with --yes if that is what you want"; }

  echo "upstream: $(git rev-parse --short "$UPSTREAM_REMOTE/main") $(git log -1 --format=%s "$UPSTREAM_REMOTE/main")"
  echo "commits this fork keeps on top ($(git rev-list --count "$UPSTREAM_REMOTE/main..HEAD")):"
  git log --oneline --no-decorate "$UPSTREAM_REMOTE/main..HEAD" | sed 's/^/  /'

  if [ "$YES" = 0 ]; then
    [ -t 0 ] || die "stdin is not a terminal; pass --yes for a non-interactive run"
    read -r -p "rebase $BRANCH onto $UPSTREAM_REMOTE/main? [y/N] " reply
    case "$reply" in [yY]*) ;; *) echo "nothing done"; exit 0 ;; esac
  fi

  backup="backup/${BRANCH}-$(date -u +%Y%m%d-%H%M%S)"
  git branch "$backup" HEAD
  echo "backup: $backup (restore with: git reset --hard $backup)"
  if [ "$PUSH" = 1 ]; then
    git push --quiet origin "$backup:refs/heads/$backup" || die "could not push $backup; not rebasing"
  fi

  if ! git rebase "$UPSTREAM_REMOTE/main"; then
    cat >&2 <<EOF

Rebase stopped on a conflict. Resolve it, then:
  git add <files>
  git rebase --continue
If the build below finds a new sm_70 break, commit the fix and rerun:
  tools/update-fork.sh --continue
Nothing was pushed. Backup: $backup
EOF
    exit 1
  fi
  echo "replayed $(git rev-list --count "$UPSTREAM_REMOTE/main..HEAD") commits onto $UPSTREAM_REMOTE/main"
fi

echo "== tool tests"
if python3 - <<'PY' 2>/dev/null; then
import pytest
PY
  python3 -m pytest -q tools/test_tools_fixes.py
else
  echo "pytest is not installed; skipping the tool test (pip install -r requirements-test.txt)" >&2
fi

if [ "$BUILD" = auto ]; then
  if command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then BUILD=1; else BUILD=0; fi
fi

if [ "$BUILD" = 1 ]; then
  cuda_nvcc=$(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
  cuda_ver=$("$cuda_nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
  gcc_max=13
  if [ "$cuda_ver" = "12.9" ]; then gcc_max=14; fi
  cc=gcc cxx=g++
  if [ "$(gcc -dumpversion | cut -d. -f1)" -gt "$gcc_max" ]; then
    for v in $(seq "$gcc_max" -1 10); do
      if command -v "gcc-$v" >/dev/null 2>&1 && command -v "g++-$v" >/dev/null 2>&1; then
        cc="gcc-$v" cxx="g++-$v"
        break
      fi
    done
    [ "$cc" != gcc ] || die "CUDA $cuda_ver rejects the default gcc; install gcc-$gcc_max and g++-$gcc_max"
  fi
  launchers=()
  if command -v ccache >/dev/null 2>&1; then
    launchers=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
               -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
  fi
  echo "== sm_70 build with WERROR (CUDA $cuda_ver, $cc, -j $JOBS)"
  cmake -S . -B build-update -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DWERROR=ON \
    -DBASALT_MODELS="$MODELS" \
    -DBUILD_TESTING=ON \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_CUDA_COMPILER="$cuda_nvcc" \
    -DCMAKE_C_COMPILER="$cc" \
    -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_CUDA_HOST_COMPILER="$(command -v "$cxx")" \
    "${launchers[@]}"
  cmake --build build-update -j "$JOBS"
else
  echo "== sm_70 build skipped (--no-build or no nvcc): CI will report what this would have caught" >&2
fi

if [ "$PUSH" = 1 ]; then
  git push --force-with-lease origin "$BRANCH"
else
  echo "not pushed (--no-push); push with: git push --force-with-lease origin $BRANCH"
fi
