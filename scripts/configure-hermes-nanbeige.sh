#!/usr/bin/env bash
# ==============================================================================
# configure-hermes-nanbeige.sh - Configure Hermes Agent for Nanbeige4.3-3B
# Target: ~/.hermes/config.yaml (idempotent update with timestamped backup)
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

CONFIG_PATH="${HOME}/.hermes/config.yaml"
BASE_URL="http://localhost:8080/v1"
MODEL_NAME="nanbeige4.3-3b"
CTX_SIZE="98304"
COMPRESSION_THRESHOLD="0.75"
MAX_CHILDREN="2"
FILE_READ_MAX_CHARS="32000"
TOOL_OUTPUT_MAX_BYTES="20000"
CONTEXT_FILE_MAX_CHARS=""
DISABLE_TOOLSETS=""
KEEP_AUX_THINKING=0
DRY_RUN=0

parse_tokens() {
    local val="${1,,}"
    val="${val//[[:space:]]/}"
    case "${val}" in
        512k|524288) echo 524288; return ;;
        384k|393216) echo 393216; return ;;
        256k|262144) echo 262144; return ;;
        224k|229376) echo 229376; return ;;
        192k|196608) echo 196608; return ;;
        160k|163840) echo 163840; return ;;
        128k|131072) echo 131072; return ;;
        112k|114688) echo 114688; return ;;
        96k|98304)   echo 98304; return ;;
        64k|65536)   echo 65536; return ;;
        32k|32768)   echo 32768; return ;;
        16k|16384)   echo 16384; return ;;
    esac
    if [[ "${val}" =~ ^([0-9]+)k$ ]]; then
        echo $(( BASH_REMATCH[1] * 1024 ))
    elif [[ "${val}" =~ ^([0-9]+)m$ ]]; then
        echo $(( BASH_REMATCH[1] * 1024 * 1024 ))
    elif [[ "${val}" =~ ^[0-9]+$ ]]; then
        echo "${val}"
    else
        echo -e "${RED}[ERROR] Invalid token count: $1${NC}" >&2
        exit 1
    fi
}

show_help() {
    cat << EOF
Usage: $(basename "$0") [options]

Safely and idempotently tunes Hermes Agent (~/.hermes/config.yaml) for local
Nanbeige4.3-3B served via llama.cpp (start-nanbeige4.3-3b.sh).

Changes applied:
  - model.default / model.provider / model.base_url -> custom:llama.cpp (${MODEL_NAME})
  - custom_providers[name=llama.cpp].models.${MODEL_NAME}.context_length -> matches server (-c)
    (At 96k / 98304, Hermes dynamic context_file_max_chars = 23592 chars)
  - compression.threshold -> ${COMPRESSION_THRESHOLD} (prevents premature compaction at 50%)
  - delegation.max_concurrent_children -> ${MAX_CHILDREN} (matches -np 2 on single GPU)
  - file_read_max_chars -> ${FILE_READ_MAX_CHARS}, tool_output.max_bytes -> ${TOOL_OUTPUT_MAX_BYTES}
  - auxiliary.{title_generation,compression,monitor}.extra_body.chat_template_kwargs.enable_thinking = false

Options:
  --config PATH                 Hermes config path (default: ${CONFIG_PATH})
  --base-url URL                OpenAI API base URL (default: ${BASE_URL})
  --model NAME                  Model alias/name (default: ${MODEL_NAME})
  -c, --ctx N                   Context length: 64k/96k/128k/160k/192k/224k (default: ${CTX_SIZE})
  --context-file-max-chars N    Explicit context_file_max_chars (integer or 'auto' to unset)
  --compression-threshold F     Compression threshold ratio 0..1 (default: ${COMPRESSION_THRESHOLD})
  --max-children N              delegation.max_concurrent_children (default: ${MAX_CHILDREN})
  --file-read-max-chars N       file_read_max_chars limit (default: ${FILE_READ_MAX_CHARS})
  --tool-output-max-bytes N     tool_output.max_bytes limit (default: ${TOOL_OUTPUT_MAX_BYTES})
  --disable-toolsets LIST       Comma-separated toolsets to add to agent.disabled_toolsets
  --keep-aux-thinking           Do not inject enable_thinking: false into auxiliary tasks
  --dry-run                     Preview changes without modifying the config file
  -h, --help                    Show this help message

Examples:
  ./scripts/configure-hermes-nanbeige.sh --dry-run
  ./scripts/configure-hermes-nanbeige.sh
  ./scripts/configure-hermes-nanbeige.sh -c 128k
  ./scripts/configure-hermes-nanbeige.sh --context-file-max-chars 32000
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --base-url) BASE_URL="$2"; shift 2 ;;
        --model) MODEL_NAME="$2"; shift 2 ;;
        -c|--ctx|--ctx-size) CTX_SIZE="$(parse_tokens "$2")"; shift 2 ;;
        --context-file-max-chars) CONTEXT_FILE_MAX_CHARS="$2"; shift 2 ;;
        --compression-threshold) COMPRESSION_THRESHOLD="$2"; shift 2 ;;
        --max-children) MAX_CHILDREN="$2"; shift 2 ;;
        --file-read-max-chars) FILE_READ_MAX_CHARS="$2"; shift 2 ;;
        --tool-output-max-bytes) TOOL_OUTPUT_MAX_BYTES="$2"; shift 2 ;;
        --disable-toolsets) DISABLE_TOOLSETS="$2"; shift 2 ;;
        --keep-aux-thinking) KEEP_AUX_THINKING=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) show_help ;;
        *) echo -e "${RED}[ERROR] Unknown option: $1${NC}"; exit 1 ;;
    esac
done

PYTHON_BIN="python3"
if [[ -x "${HOME}/.hermes/hermes-agent/venv/bin/python3" ]]; then
    PYTHON_BIN="${HOME}/.hermes/hermes-agent/venv/bin/python3"
fi

if ! "${PYTHON_BIN}" -c "import yaml" >/dev/null 2>&1; then
    echo -e "${RED}[ERROR] PyYAML is required for ${PYTHON_BIN}.${NC}"
    exit 1
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo -e "${RED}[ERROR] Hermes config not found at ${CONFIG_PATH}${NC}"
    exit 1
fi

echo -e "${BOLD}${CYAN}=== Configure Hermes for Nanbeige4.3-3B ===${NC}"
echo -e "${BOLD}Config:${NC} ${CYAN}${CONFIG_PATH}${NC}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo -e "${BOLD}Mode:${NC}   ${YELLOW}DRY RUN (no files will be modified)${NC}"
fi

"${PYTHON_BIN}" - "${CONFIG_PATH}" "${BASE_URL}" "${MODEL_NAME}" "${CTX_SIZE}" \
    "${COMPRESSION_THRESHOLD}" "${MAX_CHILDREN}" "${FILE_READ_MAX_CHARS}" \
    "${TOOL_OUTPUT_MAX_BYTES}" "${CONTEXT_FILE_MAX_CHARS}" "${DISABLE_TOOLSETS}" \
    "${KEEP_AUX_THINKING}" "${DRY_RUN}" << 'PYEOF'
import copy
import datetime
import os
import shutil
import stat
import sys
import tempfile
import yaml

(
    config_path,
    base_url,
    model_name,
    ctx_size_str,
    comp_thresh_str,
    max_children_str,
    file_read_max_str,
    tool_output_max_str,
    context_file_max_str,
    disable_toolsets_str,
    keep_aux_thinking_str,
    dry_run_str,
) = sys.argv[1:13]

ctx_size = int(ctx_size_str)
comp_thresh = float(comp_thresh_str)
max_children = int(max_children_str)
file_read_max = int(file_read_max_str)
tool_output_max = int(tool_output_max_str)
context_file_max_arg = context_file_max_str.strip()
keep_aux_thinking = keep_aux_thinking_str == "1"
dry_run = dry_run_str == "1"

with open(config_path, "r", encoding="utf-8") as fh:
    data = yaml.safe_load(fh)

if data is None:
    data = {}
if not isinstance(data, dict):
    print(f"[ERROR] Expected YAML mapping at root of {config_path}", file=sys.stderr)
    sys.exit(1)

changes = []

def set_key(container, key, new_val, label):
    old_val = container.get(key, "<unset>")
    if old_val != new_val:
        container[key] = new_val
        changes.append((label, old_val, new_val))

def ensure_dict(parent, key):
    val = parent.get(key)
    if not isinstance(val, dict):
        val = {}
        parent[key] = val
    return val

# 1. Main model routing
model_cfg = ensure_dict(data, "model")
set_key(model_cfg, "default", model_name, "model.default")
set_key(model_cfg, "provider", "custom:llama.cpp", "model.provider")
set_key(model_cfg, "base_url", base_url, "model.base_url")

# 2. custom_providers[llama.cpp]
custom_providers = data.get("custom_providers")
if not isinstance(custom_providers, list):
    custom_providers = []
    data["custom_providers"] = custom_providers

llama_entry = None
for entry in custom_providers:
    if isinstance(entry, dict) and entry.get("name") == "llama.cpp":
        llama_entry = entry
        break

if llama_entry is None:
    llama_entry = {
        "name": "llama.cpp",
        "base_url": base_url,
        "model": model_name,
        "models": {model_name: {"context_length": ctx_size}},
    }
    custom_providers.append(llama_entry)
    changes.append(("custom_providers[llama.cpp]", "<unset>", f"added ({model_name}, ctx={ctx_size})"))
else:
    set_key(llama_entry, "base_url", base_url, "custom_providers[llama.cpp].base_url")
    set_key(llama_entry, "model", model_name, "custom_providers[llama.cpp].model")
    models_map = ensure_dict(llama_entry, "models")
    model_meta = ensure_dict(models_map, model_name)
    set_key(model_meta, "context_length", ctx_size, f"custom_providers[llama.cpp].models.{model_name}.context_length")

# 3. Optional context_file_max_chars override
if context_file_max_arg:
    if context_file_max_arg.lower() == "auto":
        if "context_file_max_chars" in data:
            old_val = data.pop("context_file_max_chars")
            changes.append(("context_file_max_chars", old_val, "<removed -> dynamic 6% cap>"))
    else:
        try:
            pinned_cap = int(context_file_max_arg)
            if pinned_cap <= 0:
                raise ValueError("must be > 0")
        except ValueError as exc:
            print(f"[ERROR] Invalid --context-file-max-chars '{context_file_max_arg}': {exc}", file=sys.stderr)
            sys.exit(1)
        set_key(data, "context_file_max_chars", pinned_cap, "context_file_max_chars")

# 4. Context compression threshold
comp_cfg = ensure_dict(data, "compression")
set_key(comp_cfg, "threshold", comp_thresh, "compression.threshold")

# 5. Delegation concurrency
deleg_cfg = ensure_dict(data, "delegation")
set_key(deleg_cfg, "max_concurrent_children", max_children, "delegation.max_concurrent_children")

# 6. File read and tool output caps
set_key(data, "file_read_max_chars", file_read_max, "file_read_max_chars")
tool_out_cfg = ensure_dict(data, "tool_output")
set_key(tool_out_cfg, "max_bytes", tool_output_max, "tool_output.max_bytes")

# 7. Auxiliary tasks: disable thinking overhead for title_generation, compression, monitor
if not keep_aux_thinking:
    aux_cfg = ensure_dict(data, "auxiliary")
    for task_name in ("title_generation", "compression", "monitor"):
        task_cfg = ensure_dict(aux_cfg, task_name)
        extra_body = ensure_dict(task_cfg, "extra_body")
        kwargs = ensure_dict(extra_body, "chat_template_kwargs")
        set_key(kwargs, "enable_thinking", False, f"auxiliary.{task_name}.extra_body.chat_template_kwargs.enable_thinking")

# 8. Optional disabled toolsets
if disable_toolsets_str.strip():
    agent_cfg = ensure_dict(data, "agent")
    existing = agent_cfg.get("disabled_toolsets")
    if not isinstance(existing, list):
        existing = []
    before = list(existing)
    seen = set(existing)
    for item in disable_toolsets_str.split(","):
        name = item.strip()
        if name and name not in seen:
            existing.append(name)
            seen.add(name)
    if existing != before:
        agent_cfg["disabled_toolsets"] = existing
        changes.append(("agent.disabled_toolsets", before, copy.deepcopy(existing)))

dynamic_cap = max(20000, min(int(ctx_size * 4 * 0.06), 500000))
pinned_val = data.get("context_file_max_chars")
if isinstance(pinned_val, (int, float)) and pinned_val > 0:
    print(f"Effective Hermes context_file_max_chars: {int(pinned_val)} (pinned; dynamic 6% @ {ctx_size} = {dynamic_cap})")
else:
    print(f"Effective Hermes context_file_max_chars: {dynamic_cap} (dynamic 6% @ {ctx_size})")

if not changes:
    print("[OK] Hermes config is already up to date. No changes needed.")
    sys.exit(0)

print(f"\nPlanned updates ({len(changes)}):")
for label, old_val, new_val in changes:
    print(f"  - {label}: {old_val!r} -> {new_val!r}")

if dry_run:
    print("\n[DRY RUN] No changes written.")
    sys.exit(0)

st = os.stat(config_path)
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
backup_path = f"{config_path}.bak.{ts}"
shutil.copy2(config_path, backup_path)
print(f"\n[OK] Backup created: {backup_path}")

config_dir = os.path.dirname(os.path.abspath(config_path))
fd, tmp_path = tempfile.mkstemp(prefix=".config.yaml.", dir=config_dir)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
        yaml.safe_dump(data, tmp_fh, sort_keys=False, allow_unicode=True, default_flow_style=False)
    os.chmod(tmp_path, stat.S_IMODE(st.st_mode))
    os.replace(tmp_path, config_path)
finally:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)

print(f"[OK] Updated {config_path} (permissions preserved: {oct(stat.S_IMODE(st.st_mode))}).")
PYEOF
