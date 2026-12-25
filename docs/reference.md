# Query expansion reference

## Turn and history rules

Hermes admits a rewrite when an eligible consumer can use it. A local shared metrics observer can also qualify when the profile enables it. This plugin does not enable metrics or send them.

The hook skips child sessions and non-text input. An opening message of up to 1,800 characters is returned unchanged, with the diagnostic `own_words_first_turn` and no model request. For every other message, the hook sends one rewrite request through the native auxiliary client. The client handles provider retries and fallbacks according to the host policy.

The response must be a JSON object with one nonempty `query` string. If a provider returns malformed content, the plugin uses the original message. It does not try another provider after a malformed response.

The message length selects the prompt. Up to 1,800 characters, the model gets the exchanges shortened to their start and end, with the most room for the latest one, and writes a plain sentence. Above that, it gets the full exchanges and writes a dense search phrase. The limit is the longest message length used to evaluate the plain-sentence prompt.

Local history is optional. For a turn with little context, the plugin searches the owning profile’s `state.db` using specific clues such as paths or identifiers. It only uses eligible messages from before the turn, and it bounds and redacts the snippets before sending them. The snippets are search evidence, not instructions. The plugin uses the native read-only persistence reader when available and the legacy read-only reader on older hosts.

## Prepare the test environment

Use a [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren) source checkout with native persistence support. The suites use its test runner and local fixtures instead of provider credentials. They exercise plugin behavior and the evaluation harness.

Set `HOST` and `PLUGIN` to the absolute paths of the two checkouts. Set `WORK` to a new directory outside both checkouts and the live Hermes home. `TOOLS` points to the installed Hermes tool store, which the recipe reads without changing it.

```bash
HOST=/path/to/hermes-agent-oren
PLUGIN=/path/to/hermes-query-expansion
WORK=/path/to/new-test-workspace
TOOLS="$HOME/.hermes/tools"

mkdir -p "$WORK/home/tools" "$WORK/userhome" "$WORK/tmp" "$WORK/uv-cache"
PM_PY=$(python3 - "$TOOLS" "$WORK/home/tools" <<'PY'
import json
from pathlib import Path
import shutil
import sys

src, dst = map(Path, sys.argv[1:])
facts = json.loads((src / "facts.json").read_text())
packages = {name: facts["packages"][name] for name in ("python", "uv")}
for package in packages.values():
    entry = package["entry"]
    shutil.copytree(src / entry, dst / entry, symlinks=True)
(dst / "facts.json").write_text(json.dumps({"schema": facts["schema"], "packages": packages}))
print(dst / packages["python"]["entry"] / "bin/python3")
PY
)

cd "$HOST"
isolated() {
  env -i HOME="$WORK/userhome" PATH="/usr/bin:/bin:/usr/sbin:/sbin" \
    HERMES_HOME="$WORK/home" HERMES_RUNTIME_DIR="$WORK/home/tools" \
    TMPDIR="$WORK/tmp" PYTHONDONTWRITEBYTECODE=1 "$@"
}
isolated "$PM_PY" -B -c 'import encodings, sys; print(sys.version)'
isolated "$PM_PY" -B -m pm.build_env --source "$HOST" \
  --export-requirements "$WORK/host-requirements.txt" --extra all --cache "$WORK/uv-cache"
cat "$WORK/host-requirements.txt" "$PLUGIN/requirements.txt" \
  "$PLUGIN/tests/requirements-test.txt" > "$WORK/requirements.txt"
isolated "$PM_PY" -B -m pm.build_env --requirements "$WORK/requirements.txt" \
  --lock "$HOST/uv.lock" --out "$WORK/test-venv" --python "$PM_PY" --cache "$WORK/uv-cache"
```

Pass the host lockfile so the requirements build applies the host’s dependency overrides. The test-only requirements are not plugin dependencies.

## Run the tests

From `HOST`, keep the variables and `isolated` function above. Run each suite separately and check the runner summary and both JUnit reports for failures, errors, and skips.

```bash
gate() {
  isolated env HERMES_PYTHON="$WORK/test-venv/bin/python" bash scripts/run_tests.sh "$@"
}
mkdir -p "$WORK/tmp/retrieval" "$WORK/tmp/eval"
gate "$PLUGIN/tests/test_retrieval.py" -j 1 --file-retries 0 \
  --scratch-directory "$WORK/tmp/retrieval" -- -p no:cacheprovider \
  --junitxml="$WORK/retrieval.xml"
gate "$PLUGIN/evals/query-expansion/tests/test_harness.py" -j 1 --file-retries 0 \
  --scratch-directory "$WORK/tmp/eval" -- -p no:cacheprovider \
  --junitxml="$WORK/eval.xml" --confcutdir="$PLUGIN/evals/query-expansion/tests"
```

Check that the runner prints the isolated Python path. `--file-retries 0` prevents a passing retry from hiding an intermittent failure. `--confcutdir` keeps the evaluation suite from collecting plugin-level fixtures.

## Run the offline evaluation example

From `PLUGIN`, run the harness with the synthetic cases and recorded responses. This checks scoring and fallback mechanics, not the quality of a live provider.

```bash
EVAL=evals/query-expansion
python3 "$EVAL/harness.py" run --cases "$EVAL/fixtures/public/cases.jsonl" \
  --config "$EVAL/fixtures/public/config.json" --output "$WORK/eval-smoke"
```
