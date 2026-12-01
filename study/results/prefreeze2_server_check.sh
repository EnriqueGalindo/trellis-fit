#!/bin/zsh
# server_check.sh LABEL BIN_DIR MODEL.gguf FLAGS...   start llama-server, wait for /health, send one chat request.
label=$1; bin=$2; model=$3; shift 3
L=$HOME/llm-trellis/logs/prefreeze; port=$((18800 + RANDOM % 900))
$bin/llama-server -m $model --host 127.0.0.1 --port $port "$@" > $L/server_$label.log 2>&1 &
pid=$!
ok=""
for i in {1..180}; do
  kill -0 $pid 2>/dev/null || break
  curl -s -m 2 http://127.0.0.1:$port/health 2>/dev/null | grep -q '"ok"' && { ok=1; break; }
  /bin/sleep 2
done
if [[ -z $ok ]]; then
  echo "$label: server did not come up: $(grep -iE 'error|unknown|invalid|cannot run|failed' $L/server_$label.log | head -2 | cut -c1-200 | tr '\n' '|')"
  kill $pid 2>/dev/null; exit 1
fi
curl -s -m 600 -o $L/server_$label.response.json http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France? Answer with just the city name."}],"max_tokens":400,"temperature":0}'
python3 - "$label" $L/server_$label.response.json <<'PY'
import json,sys
d=json.load(open(sys.argv[2])); m=d["choices"][0]["message"]
c=(m.get("content") or "").strip(); r=(m.get("reasoning_content") or "")
print(f"{sys.argv[1]}: served; content={c[:80]!r}; reasoning chars={len(r)}; finish={d['choices'][0].get('finish_reason')}; paris={'Paris' in c or 'Paris' in r}")
PY
grep -oE "offloaded [0-9]+/[0-9]+ layers to GPU" $L/server_$label.log | head -1
kill $pid 2>/dev/null; wait $pid 2>/dev/null
