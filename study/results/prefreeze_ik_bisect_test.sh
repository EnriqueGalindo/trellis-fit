#!/bin/zsh
# Build ik_llama.cpp at the checked-out commit and ask a qwen35 model one question on CPU and on Metal.
# Exit 0: Metal answers "Paris" (good). Exit 1: CPU answers but Metal does not (bad). Exit 125: cannot judge (skip).
export PATH="$HOME/.local/bin:$PATH"
W=${IK_TREE:-$HOME/llm-trellis/tools/ik_llama.cpp-bisect}
M=${IK_MODEL:-$HOME/llm-trellis/models/ik_check/Ornith-1.5-9B-Q4_K_M.gguf}
L=$HOME/llm-trellis/logs/prefreeze/ik_bisect
cd $W || exit 125
h=$(git rev-parse --short=8 HEAD); d=$(git log -1 --format=%cd --date=short)
note() { echo "$h $d $*" >> $L/summary.txt; echo "$h $d $*"; }
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF > $L/$h.build.log 2>&1 || { note "SKIP cmake failed"; exit 125; }
cmake --build build --config Release -j 14 --target llama-cli >> $L/$h.build.log 2>&1 || { note "SKIP build failed"; exit 125; }
ask() { perl -e 'alarm 300; exec @ARGV' build/bin/llama-cli -m $M -p "The capital of France is" -n 16 -ngl $1 --temp 0 --no-display-prompt 2> $L/$h.ngl$1.err < /dev/null | head -c 200 | tr '\n' ' '; }
cpu=$(ask 0)
[[ "$cpu" == *Paris* ]] || { note "SKIP cpu did not answer: ${cpu[1,60]}"; exit 125; }
gpu=$(ask 99)
off=$(grep -oE "offloaded [0-9]+/[0-9]+ layers" $L/$h.ngl99.err | head -1)
crash=$(grep -oE "GGML_ASSERT\([^)]*\) failed|error: [^\n]{0,60}" $L/$h.ngl99.err | head -1)
if [[ "$gpu" == *Paris* ]]; then note "GOOD ($off) metal: ${gpu[1,50]}"; exit 0
elif [[ -n "$crash" ]]; then note "BAD-CRASH ($off) $crash"; exit 1
else note "BAD-GARBAGE ($off) metal: ${gpu[1,50]}"; exit 1; fi
