#!/usr/bin/env bash
# ============================================================================
# neuron-nki-mxfp8-matmul-config-tuning: environment setup
#
# Installs what the tuning workflow needs on top of the Neuron SDK, into the SAME Python
# environment that runs training (tuning and training must share one compiler and one set of
# kernels). The Neuron SDK itself (neuronx-cc, nki, torch-neuronx, neuron-explorer) must already
# be installed and its venv active: this script never installs or upgrades it.
#
#   component   provides                                         default source
#   ---------   ----------------------------------------------   ------------------------------
#   nkilib      matmul_mxfp8 resolver + call dump                 pip: nki-library
#   torchao     MXFP8 NKI ops that pass the tuned file through     none: pass --torchao
#   torchtitan  --mxfp8_matmul_configs training-config override    git: aws-neuron/torchtitan-neuron
#
# Each component is checked first (kct.py doctor --deps-only) and installed only if its check
# fails, so the script is safe to re-run. A source is a pip requirement (nki-library==0.0.3),
# a git URL (git+https://github.com/...@branch), or a local checkout / wheel path.
#
# Usage:
#   bash setup_env.sh --dry-run                     # report the plan, change nothing
#   bash setup_env.sh                               # install what is missing
#   bash setup_env.sh --torchao /path/to/torchao    # local checkout or wheel
#   bash setup_env.sh --python /opt/venv/bin/python --nkilib "git+https://github.com/aws-neuron/nki-library@<branch>"
#
# Exit codes:
#   0  every dependency check passes; prints RESOLVED:KCT_PYTHON=<python>
#   2  hard failure: no Neuron SDK in this Python, bad arguments, or pip failed
#   3  still missing after install (the doctor lines above say what), or a component has no
#      source (torchao without --torchao)
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${KCT_PYTHON:-python3}"
NKILIB_SRC="${KCT_NKILIB_SRC:-nki-library}"
TORCHAO_SRC="${KCT_TORCHAO_SRC:-}"
TORCHTITAN_SRC="${KCT_TORCHTITAN_SRC:-git+https://github.com/aws-neuron/torchtitan-neuron.git}"
DEPS_DIR="${KCT_DEPS_DIR:-$HOME/.cache/neuron-mxfp8-tuning}"
DRY_RUN=false

usage() { sed -n '2,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)      PY="$2"; shift 2 ;;
        --nkilib)      NKILIB_SRC="$2"; shift 2 ;;
        --torchao)     TORCHAO_SRC="$2"; shift 2 ;;
        --torchtitan)  TORCHTITAN_SRC="$2"; shift 2 ;;
        --deps-dir)    DEPS_DIR="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=true; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done

say() { echo "[setup] $*"; }

# ── 1. The Neuron SDK must already be here ──────────────────────────────────
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "  ✗ python '$PY' not found; activate the Neuron SDK venv or pass --python" >&2; exit 2
fi
PY="$(command -v "$PY")"
if ! "$PY" -c "import neuronxcc, torch, torch_neuronx" >/dev/null 2>&1; then
    echo "  ✗ $PY has no Neuron SDK (neuronxcc / torch / torch_neuronx do not import)." >&2
    echo "    Install the Neuron SDK and activate its venv first:" >&2
    echo "    https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/quick-start/index.html" >&2
    exit 2
fi
say "python: $PY"

# ── 2. What is missing? ─────────────────────────────────────────────────────
DOCTOR_WD="$(mktemp -d)"; TMP_CONSTRAINTS=""
cleanup() { rm -rf "$DOCTOR_WD"; [[ -n "$TMP_CONSTRAINTS" ]] && rm -f "$TMP_CONSTRAINTS"; return 0; }
trap cleanup EXIT
doctor() { "$PY" "$HERE/kct.py" doctor --deps-only --workdir "$DOCTOR_WD" 2>&1 || true; }
$DRY_RUN || mkdir -p "$DEPS_DIR"
REPORT="$(doctor)"
echo "$REPORT"
failing() { grep -q "^\[FAIL\] $1" <<<"$REPORT"; }
NEED=()
failing "nkilib" && NEED+=(nkilib)
failing "torchao" && NEED+=(torchao)
failing "torchtitan" && NEED+=(torchtitan)
if [[ ${#NEED[@]} -eq 0 ]]; then
    say "all dependency checks pass; nothing to install"
    echo "RESOLVED:KCT_PYTHON=$PY"; exit 0
fi
say "missing: ${NEED[*]}"

# ── 3. Install the missing ones, never moving the SDK ───────────────────────
# Pin the SDK packages to the installed versions so no dependency upgrade replaces them.
if $DRY_RUN; then CONSTRAINTS="$(mktemp)"; TMP_CONSTRAINTS="$CONSTRAINTS"; else CONSTRAINTS="$DEPS_DIR/sdk-constraints.txt"; fi
"$PY" - "$CONSTRAINTS" <<'EOF'
import sys
from importlib.metadata import PackageNotFoundError, version
pins = []
for d in ("torch", "torch-neuronx", "neuronx-cc", "nki", "torch-xla", "libneuronxla"):
    try:
        pins.append(f"{d}=={version(d)}")
    except PackageNotFoundError:
        pass
open(sys.argv[1], "w").write("\n".join(pins) + "\n")
EOF

# A source becomes pip arguments: a local dir installs editable, anything else is passed through.
pip_args_for() {
    local src="$1" name="$2"
    if [[ -d "$src" ]]; then
        echo "-e $src"
    elif [[ "$src" == git+* && "$name" == "torchtitan" ]]; then
        # torchtitan-neuron installs from a checkout (its README: pip install -e .)
        local dir="$DEPS_DIR/torchtitan-neuron" url="${src#git+}" ref=""
        if [[ "$url" =~ ^(.+\.git)@([^/]+)$ ]]; then url="${BASH_REMATCH[1]}"; ref="${BASH_REMATCH[2]}"; fi
        if $DRY_RUN; then echo "-e $dir   (after: git clone $url${ref:+ --branch $ref} $dir)"; return; fi
        if [[ ! -d "$dir/.git" ]]; then
            git clone --quiet ${ref:+--branch "$ref"} "$url" "$dir" >&2
        elif [[ -n "$ref" ]]; then  # re-run with a ref: move the existing checkout to it, not the old clone
            git -C "$dir" remote set-url origin "$url" >&2
            git -C "$dir" fetch --quiet origin "$ref" >&2
            git -C "$dir" checkout --quiet FETCH_HEAD >&2
        fi
        echo "-e $dir"
    else
        echo "$src"
    fi
}

STATUS=0
for comp in "${NEED[@]}"; do
    case "$comp" in
        nkilib)     src="$NKILIB_SRC" ;;
        torchao)    src="$TORCHAO_SRC" ;;
        torchtitan) src="$TORCHTITAN_SRC" ;;
    esac
    if [[ -z "$src" ]]; then
        echo "  ✗ $comp: no source. torchao with Neuron MXFP8 support is not on a public index;" >&2
        echo "    pass --torchao <pip requirement | git URL | local path> (or set KCT_TORCHAO_SRC)." >&2
        STATUS=3; continue
    fi
    args="$(pip_args_for "$src" "$comp")"
    # nkilib needs only neuronx-cc and nki, which the SDK provides; --no-deps keeps pip from
    # rejecting internal compiler builds (2.0.x) against the wheel's public version floor.
    [[ "$comp" == "nkilib" ]] && args="--no-deps $args"
    if $DRY_RUN; then
        say "would run: $PY -m pip install -c $CONSTRAINTS $args"
        continue
    fi
    say "installing $comp from $src"
    # shellcheck disable=SC2086
    if ! "$PY" -m pip install --quiet -c "$CONSTRAINTS" $args; then
        echo "  ✗ pip install failed for $comp ($src)" >&2; exit 2
    fi
done

if $DRY_RUN; then
    say "dry run: nothing changed"; exit $STATUS
fi

# ── 4. Validate ─────────────────────────────────────────────────────────────
REPORT="$(doctor)"
echo "$REPORT"
if grep -q "^doctor: PASS" <<<"$REPORT"; then
    say "environment ready"
    echo "RESOLVED:KCT_PYTHON=$PY"; exit 0
fi
cat >&2 <<EOF
  ✗ some checks still fail (lines above). Usually a source that does not carry the change yet:
    nkilib needs experimental/matmul_mxfp8/matmul_mxfp8_tuning.py (resolver + call dump);
    use the nki-library branch or release that matches your neuronx-cc and contains it.
EOF
exit 3
