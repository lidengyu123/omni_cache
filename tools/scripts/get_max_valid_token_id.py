import os
import json
import sys

if len(sys.argv) != 2:
    sys.exit(1)

model_path = sys.argv[1]
tokenizer_json = os.path.join(model_path, "tokenizer.json")

try:
    with open(tokenizer_json, encoding="utf-8") as f:
        data = json.load(f)
    added_tokens = data["added_tokens"]
    max_id = max(t["id"] for t in added_tokens if "id" in t)
    print(f'export MAX_VALID_TOKEN_ID={max_id}')
except Exception:
    sys.exit(1)
