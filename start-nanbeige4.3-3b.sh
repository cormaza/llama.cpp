#!/usr/bin/env bash
# ==============================================================================
# start-nanbeige4.3-3b.sh - Launcher for Nanbeige4.3-3B (22x2 looped, 512k ctx)
# Model:    https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF
# Base:     https://huggingface.co/Nanbeige/Nanbeige4.3-3B
# Hardware: AMD Radeon RX 9060 XT (16GB VRAM, ROCm / HIP gfx1200)
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${SCRIPT_DIR}/build-amd/bin"
SERVER_BIN="${SERVER_BIN:-${BIN_DIR}/llama-server}"
MODELS_DIR="${SCRIPT_DIR}/models/Nanbeige4.3-3B-GGUF"

MODEL_PATH=""
PRESET="agent"
REASONING="on"
REASONING_FORMAT="deepseek"
REASONING_BUDGET=""
PRESERVE_THINKING=""
TOOL_FORMAT="xml"

HOST="0.0.0.0"
PORT=8080
SLOTS=2
ENABLE_KV_UNIFIED=1
CTX_SIZE=""
BATCH_SIZE=2048
UBATCH_SIZE=512
CHECKPOINT_MIN_STEP=2048
KV_K=""
KV_V=""
GPU_LAYERS=99
THREADS=8
TEMP=""
TOP_P=""
TOP_K=""
MIN_P="0.0"
PRESENCE_PENALTY="0.0"
REPEAT_PENALTY="1.0"
ALIAS="nanbeige4.3-3b,nanbeige4.3,nanbeige,Nanbeige4.3-3B"
SKIP_ARCH_CHECK=0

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

format_tokens_k() {
    local n="$1"
    if [[ $(( n % 1024 )) -eq 0 ]]; then
        echo "$(( n / 1024 ))k"
    else
        echo "${n}"
    fi
}

LOCAL_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{print $7}' | head -n1 || echo "127.0.0.1")"

show_help() {
    cat << EOF
Usage: $(basename "$0") [options]

Starts llama-server for Nanbeige4.3-3B (4.17B total / 3B non-embedding,
22 physical x 2 looped = 44 logical KV layers, GQA 48 Q / 8 KV heads, 512k native ctx).
Tuned for AMD Radeon RX 9060 XT (16 GB VRAM, ROCm / HIP gfx1200) and local agentic workflows.

Note on KV cache & compiled HIP FlashAttention kernels:
  Because num_loops=2 expands KV to 44 logical layers, q8_0/q8_0 KV uses ~93.5 KiB/tok
  (~8.77 GiB @ 96k) and q4_0/q4_0 uses ~49.5 KiB/tok (~6.19 GiB @ 128k).
  Auto-defaults pick q8_0/q8_0 or q4_0/q4_0 so HIP FlashAttention uses fast compiled
  kernels (build-amd ships q4_0-q4_0, q8_0-q8_0, f16-f16, bf16-bf16).

Auto-sized defaults for RX 9060 XT 16 GB (100% GPU):
  - Q6_K   (3.47 GiB): 96k ctx + q8_0/q8_0 KV (~12.9 GiB) [RECOMMENDED: QAD + RL-QAT]
                       Pass -c 128k or -c 192k for auto q4_0/q4_0 KV (~10.4 / ~13.5 GiB)
  - Q8_0   (4.13 GiB): 96k ctx + q8_0/q8_0 KV (~13.6 GiB) or -c 128k/192k w/ q4_0 KV
  - Q4_K_M (2.60 GiB): 128k ctx + q4_0/q4_0 KV (~9.5 GiB) or -c 192k/224k (~12.6 / ~14.1 GiB)
  - BF16   (7.77 GiB): 64k ctx + q8_0/q8_0 KV (~14.3 GiB) or -c 128k w/ q4_0 KV (~14.7 GiB)

Official sampling & template defaults:
  - Agentic (--agent, default): temp=1.0, top_p=0.95, top_k=20, min_p=0.0, preserve_thinking=true
  - Chat (--chat):              temp=0.6, top_p=0.95, top_k=20, min_p=0.0, preserve_thinking=false
  - Non-thinking (--no-thinking): temp=0.6, top_p=0.95, top_k=20, min_p=0.0, --reasoning off

Options:
  -m, --model PATH               Path to GGUF file (auto-detected if omitted)
  -a, --alias NAMES              Model alias list (default: ${ALIAS})
  -c, --ctx, --ctx-size N        Context size: 64k/96k/128k/160k/192k/224k (default: auto by quant)
  -np, --slots N                 Parallel slots (default: ${SLOTS})
  -kvu, --kv-unified             Share single unified KV buffer across slots (default: enabled)
  -no-kvu, --no-kv-unified       Disable unified KV buffer
  -cms, --checkpoint-min-step N  Context checkpoint min step in tokens (default: ${CHECKPOINT_MIN_STEP})
  -ngl, --gpu-layers N           GPU layers to offload (default: ${GPU_LAYERS})
  -b, --batch-size N             Logical batch size (default: ${BATCH_SIZE})
  -ub, --ubatch-size N           Physical micro-batch size (default: ${UBATCH_SIZE})
  --kv-quant TYPE                Set both K and V cache quant (e.g. f16|q8_0|q4_0|q5_1)
  --kv-k TYPE                    K cache quant override
  --kv-v TYPE                    V cache quant override
  --agent                        Use official agentic/tool-use preset (default)
  --chat                         Use official reasoning/chat preset
  --reasoning MODE               Reasoning mode: on|off|auto (default: ${REASONING})
  --reasoning-format FORMAT      Reasoning format: deepseek|deepseek-legacy|none (default: ${REASONING_FORMAT})
  --reasoning-budget N           Thinking token budget (-1 unlimited, 0 instant end; default: unset)
  --thinking                     Alias for --reasoning on
  --no-thinking                  Alias for --reasoning off
  --preserve-thinking            Preserve thinking traces across turns (default in --agent)
  --no-preserve-thinking         Strip older thinking traces across turns (default in --chat)
  --tool-format FORMAT           Tool call format: xml|json (default: ${TOOL_FORMAT})
  --temp N                       Sampling temperature override
  --top-p N                      Top-p sampling override
  --top-k N                      Top-k sampling override
  --min-p N                      Min-p sampling override (default: ${MIN_P})
  --presence-penalty N           Presence penalty override (default: ${PRESENCE_PENALTY})
  --repeat-penalty N             Repeat penalty override (default: ${REPEAT_PENALTY})
  -t, --threads N                CPU threads (default: ${THREADS})
  -p, --port PORT                Server port (default: ${PORT})
  --host HOST                    Host address to bind (default: ${HOST})
  --skip-arch-check              Skip binary check for nanbeige support
  -h, --help                     Show this help message
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model) MODEL_PATH="$2"; shift 2 ;;
        -a|--alias) ALIAS="$2"; shift 2 ;;
        -c|--ctx|--ctx-size) CTX_SIZE="$(parse_tokens "$2")"; shift 2 ;;
        -np|--slots) SLOTS="$2"; shift 2 ;;
        -kvu|--kv-unified) ENABLE_KV_UNIFIED=1; shift ;;
        -no-kvu|--no-kv-unified) ENABLE_KV_UNIFIED=0; shift ;;
        -cms|--checkpoint-min-step) CHECKPOINT_MIN_STEP="$2"; shift 2 ;;
        -ngl|--gpu-layers) GPU_LAYERS="$2"; shift 2 ;;
        -b|--batch-size) BATCH_SIZE="$2"; shift 2 ;;
        -ub|--ubatch-size) UBATCH_SIZE="$2"; shift 2 ;;
        --kv-quant) KV_K="$2"; KV_V="$2"; shift 2 ;;
        --kv-k) KV_K="$2"; shift 2 ;;
        --kv-v) KV_V="$2"; shift 2 ;;
        --agent) PRESET="agent"; shift ;;
        --chat) PRESET="chat"; shift ;;
        --reasoning) REASONING="$2"; shift 2 ;;
        --reasoning-format) REASONING_FORMAT="$2"; shift 2 ;;
        --reasoning-budget) REASONING_BUDGET="$2"; shift 2 ;;
        --thinking) REASONING="on"; shift ;;
        --no-thinking) REASONING="off"; shift ;;
        --preserve-thinking) PRESERVE_THINKING=1; shift ;;
        --no-preserve-thinking) PRESERVE_THINKING=0; shift ;;
        --tool-format) TOOL_FORMAT="$2"; shift 2 ;;
        --temp) TEMP="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --top-k) TOP_K="$2"; shift 2 ;;
        --min-p) MIN_P="$2"; shift 2 ;;
        --presence-penalty) PRESENCE_PENALTY="$2"; shift 2 ;;
        --repeat-penalty) REPEAT_PENALTY="$2"; shift 2 ;;
        -t|--threads) THREADS="$2"; shift 2 ;;
        -p|--port) PORT="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --skip-arch-check) SKIP_ARCH_CHECK=1; shift ;;
        -h|--help) show_help ;;
        *) echo -e "${RED}[ERROR] Unknown option: $1${NC}"; exit 1 ;;
    esac
done

case "${REASONING}" in
    on|off|auto) ;;
    *) echo -e "${RED}[ERROR] Invalid --reasoning mode '${REASONING}'. Use on, off, or auto.${NC}"; exit 1 ;;
esac

case "${PRESET}" in
    agent|chat) ;;
    *) echo -e "${RED}[ERROR] Invalid preset '${PRESET}'. Use --agent or --chat.${NC}"; exit 1 ;;
esac

case "${TOOL_FORMAT}" in
    xml|json) ;;
    *) echo -e "${RED}[ERROR] Invalid --tool-format '${TOOL_FORMAT}'. Use xml or json.${NC}"; exit 1 ;;
esac

if [[ ! -x "${SERVER_BIN}" ]]; then
    echo -e "${RED}[ERROR] llama-server binary not found at ${SERVER_BIN}${NC}"
    echo -e "Build first with: ${YELLOW}./scripts/build-amd-rocm.sh${NC}"
    exit 1
fi

if [[ "${SKIP_ARCH_CHECK}" -eq 0 ]]; then
    CHECK_TARGET="${SERVER_BIN}"
    if [[ -r "${BIN_DIR}/libllama.so" ]]; then
        CHECK_TARGET="${BIN_DIR}/libllama.so"
    fi
    if ! grep -aq "nanbeige" "${CHECK_TARGET}" && ! grep -aq "nanbeige" "${SERVER_BIN}"; then
        echo -e "${RED}[ERROR] Current build does not include 'nanbeige' architecture support.${NC}"
        echo -e "Rebuild with: ${YELLOW}./scripts/build-amd-rocm.sh${NC}"
        echo -e "Use ${YELLOW}--skip-arch-check${NC} to bypass this preflight check."
        exit 1
    fi
fi

if [[ -z "${MODEL_PATH}" ]]; then
    for candidate_name in \
        Nanbeige4.3-3B-Q6_K.gguf \
        Nanbeige4.3-3B-Q8_0.gguf \
        Nanbeige4.3-3B-Q4_K_M.gguf \
        Nanbeige4.3-3B-BF16.gguf; do
        candidate="${MODELS_DIR}/${candidate_name}"
        if [[ -f "${candidate}" ]]; then
            MODEL_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}" ]]; then
    echo -e "${RED}[ERROR] No Nanbeige4.3-3B GGUF found in ${MODELS_DIR}${NC}"
    echo -e "Download first with: ${YELLOW}./scripts/download-nanbeige4.3-3b.sh${NC}"
    exit 1
fi

MODEL_BASENAME="$(basename "${MODEL_PATH}")"

auto_kv_pair() {
    local cutoff="$1"
    local default_pair_below="$2"
    local default_pair_above="$3"
    if [[ -z "${KV_K}" && -z "${KV_V}" ]]; then
        if [[ "${CTX_SIZE}" -le "${cutoff}" ]]; then
            KV_K="${default_pair_below}"
            KV_V="${default_pair_below}"
        else
            KV_K="${default_pair_above}"
            KV_V="${default_pair_above}"
        fi
    elif [[ -z "${KV_K}" ]]; then
        KV_K="${KV_V}"
    elif [[ -z "${KV_V}" ]]; then
        KV_V="${KV_K}"
    fi
}

if [[ "${MODEL_BASENAME}" == *"Q6_K"* ]]; then
    CTX_SIZE="${CTX_SIZE:-98304}"
    auto_kv_pair 98304 "q8_0" "q4_0"
    if [[ "${CTX_SIZE}" -gt 229376 ]]; then
        echo -e "${YELLOW}[WARN] Q6_K (3.47 GiB) with >224k context may exceed 16 GB VRAM. Consider -c 192k or -c 96k.${NC}"
    fi
elif [[ "${MODEL_BASENAME}" == *"Q8_0"* ]]; then
    CTX_SIZE="${CTX_SIZE:-98304}"
    auto_kv_pair 98304 "q8_0" "q4_0"
    if [[ "${CTX_SIZE}" -gt 196608 ]]; then
        echo -e "${YELLOW}[WARN] Q8_0 (4.13 GiB) with >192k context may exceed 16 GB VRAM. Consider -c 192k or -c 96k.${NC}"
    fi
elif [[ "${MODEL_BASENAME}" == *"Q4_K_M"* ]]; then
    CTX_SIZE="${CTX_SIZE:-131072}"
    auto_kv_pair 98304 "q8_0" "q4_0"
    if [[ "${CTX_SIZE}" -gt 229376 ]]; then
        echo -e "${YELLOW}[WARN] Q4_K_M (2.60 GiB) with >224k context may exceed 16 GB VRAM. Consider -c 224k or -c 128k.${NC}"
    fi
elif [[ "${MODEL_BASENAME}" == *"BF16"* ]]; then
    CTX_SIZE="${CTX_SIZE:-65536}"
    auto_kv_pair 65536 "q8_0" "q4_0"
    if [[ "${CTX_SIZE}" -gt 131072 ]]; then
        echo -e "${YELLOW}[WARN] BF16 (7.77 GiB) with >128k context exceeds 16 GB VRAM. Use -c 64k or -c 128k w/ q4_0 KV.${NC}"
    fi
else
    CTX_SIZE="${CTX_SIZE:-98304}"
    auto_kv_pair 98304 "q8_0" "q4_0"
fi

CMAKE_CACHE="${SCRIPT_DIR}/build-amd/CMakeCache.txt"
if [[ -r "${CMAKE_CACHE}" ]]; then
    FA_ALL="$(grep -E '^GGML_CUDA_FA_ALL_QUANTS:BOOL=' "${CMAKE_CACHE}" | cut -d= -f2 || true)"
    FA_QUANTS="$(grep -E '^GGML_CUDA_FA_QUANTS:STRING=' "${CMAKE_CACHE}" | cut -d= -f2 || true)"
    KV_PAIR="${KV_K}-${KV_V}"
    if [[ "${FA_ALL}" != "ON" && -n "${FA_QUANTS}" ]]; then
        if [[ ";${FA_QUANTS};" != *";${KV_PAIR};"* ]]; then
            echo -e "${YELLOW}[WARN] KV pair '${KV_PAIR}' is not compiled in GGML_CUDA_FA_QUANTS (${FA_QUANTS}).${NC}"
            echo -e "${YELLOW}[WARN] HIP FlashAttention will fall back to f16 conversion (slower decode).${NC}"
            echo -e "${YELLOW}[WARN] To use '${KV_PAIR}' natively, rebuild with -DGGML_CUDA_FA_QUANTS=\"${FA_QUANTS};${KV_PAIR}\" or use q8_0/q4_0.${NC}"
        fi
    fi
fi

if [[ -z "${PRESERVE_THINKING}" ]]; then
    if [[ "${PRESET}" == "agent" ]]; then
        PRESERVE_THINKING=1
    else
        PRESERVE_THINKING=0
    fi
fi

if [[ "${REASONING}" == "off" || "${PRESET}" == "chat" ]]; then
    TEMP="${TEMP:-0.6}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-20}"
else
    TEMP="${TEMP:-1.0}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-20}"
fi

KVU_ARG="-no-kvu"
KVU_STATUS="split"
if [[ "${ENABLE_KV_UNIFIED}" -eq 1 ]]; then
    KVU_ARG="-kvu"
    KVU_STATUS="unified"
fi

REASONING_ARGS=(--reasoning "${REASONING}" --reasoning-format "${REASONING_FORMAT}")
if [[ "${PRESERVE_THINKING}" -eq 1 ]]; then
    REASONING_ARGS+=(--reasoning-preserve)
    PRESERVE_STATUS="true"
else
    REASONING_ARGS+=(--no-reasoning-preserve)
    PRESERVE_STATUS="false"
fi
REASONING_STATUS="${REASONING} (format=${REASONING_FORMAT}, preserve=${PRESERVE_STATUS})"
if [[ -n "${REASONING_BUDGET}" ]]; then
    REASONING_ARGS+=(--reasoning-budget "${REASONING_BUDGET}")
    REASONING_STATUS="${REASONING_STATUS}, budget=${REASONING_BUDGET}"
fi

TEMPLATE_ARGS=()
if [[ "${TOOL_FORMAT}" == "json" ]]; then
    TEMPLATE_ARGS+=(--chat-template-kwargs '{"tool_call_format":"json"}')
fi

echo -e "${BOLD}${CYAN}=== Nanbeige4.3-3B Server (ROCm / HIP) ===${NC}"
echo -e "${BOLD}Model:${NC}            ${CYAN}${MODEL_PATH}${NC}"
echo -e "${BOLD}Architecture:${NC}     ${GREEN}nanbeige (22x2 looped = 44 KV layers, 8 KV heads, 512k native)${NC}"
echo -e "${BOLD}Preset / Tools:${NC}   ${GREEN}${PRESET} (tool_call_format=${TOOL_FORMAT})${NC}"
echo -e "${BOLD}Context:${NC}          ${GREEN}${CTX_SIZE} ($(format_tokens_k "${CTX_SIZE}"), slots=${SLOTS}, ${KVU_STATUS}, KV=${KV_K}/${KV_V}, cms=${CHECKPOINT_MIN_STEP})${NC}"
echo -e "${BOLD}Batch / uBatch:${NC}   ${GREEN}${BATCH_SIZE} / ${UBATCH_SIZE}${NC}"
echo -e "${BOLD}GPU Layers (-ngl):${NC}${GREEN}${GPU_LAYERS} (-sm none, -fa on)${NC}"
echo -e "${BOLD}Reasoning:${NC}        ${GREEN}${REASONING_STATUS}${NC}"
echo -e "${BOLD}Sampling:${NC}         ${GREEN}temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY}${NC}"
echo -e "${BOLD}Web UI:${NC}           ${CYAN}http://${LOCAL_IP}:${PORT}${NC}"
echo -e "${BOLD}OpenAI API Base:${NC}  ${CYAN}http://${LOCAL_IP}:${PORT}/v1${NC}\n"

exec "${SERVER_BIN}" \
    -m "${MODEL_PATH}" \
    --alias "${ALIAS}" \
    --host "${HOST}" \
    --port "${PORT}" \
    -c "${CTX_SIZE}" \
    -np "${SLOTS}" \
    "${KVU_ARG}" \
    -cms "${CHECKPOINT_MIN_STEP}" \
    -b "${BATCH_SIZE}" \
    -ub "${UBATCH_SIZE}" \
    -ctk "${KV_K}" \
    -ctv "${KV_V}" \
    -ngl "${GPU_LAYERS}" \
    -sm none \
    -fa on \
    -t "${THREADS}" \
    --jinja \
    "${REASONING_ARGS[@]}" \
    "${TEMPLATE_ARGS[@]}" \
    --temp "${TEMP}" \
    --top-p "${TOP_P}" \
    --top-k "${TOP_K}" \
    --min-p "${MIN_P}" \
    --presence-penalty "${PRESENCE_PENALTY}" \
    --repeat-penalty "${REPEAT_PENALTY}"
