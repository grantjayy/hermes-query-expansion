# hermes-query-expansion

This Hermes plugin turns a human message and its context into a standalone search query. Hermes shares the query across retrieval features for that turn.

## Why

- A message like “do that again” does not name what to search for. The rewrite uses earlier turns to resolve the reference.
- Memory recall and the [skill resolver](https://github.com/grantjayy/hermes-skill-resolver) share the rewrite instead of making separate model requests.
- When the rewrite fails, Hermes uses the original message for retrieval.

## Requirements

- [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren) with the `expand_retrieval_query` hook and the `memory_query_rewrite` auxiliary route. The route selects the model for this background task.
- Upstream [Hermes Agent](https://github.com/NousResearch/hermes-agent) has the route but does not expose the hook this plugin needs.
- The default route uses Cerebras and needs `CEREBRAS_API_KEY`. You can use a different provider and its credentials instead.
- Enable a consumer, such as [Honcho memory](https://github.com/grantjayy/hermes-honcho-memory) or the skill resolver, to use the shared query.

## Install

1. Install Hermes Agent Oren and set up a profile.
2. Run `hermes plugins install grantjayy/hermes-query-expansion`.
3. Run `hermes plugins list` to check that the plugin is enabled. If it is disabled, run `hermes plugins enable hermes-query-expansion`.
4. Set `CEREBRAS_API_KEY` in the profile’s `.env`, or configure another provider in `config.yaml`.

For a named profile, use `hermes -p PROFILE` in each command.

## Configuration

The plugin has no settings of its own. The host supplies the default route. To override it, edit `auxiliary.memory_query_rewrite` in the profile’s `config.yaml`.

This example keeps the default model and adds a fallback on another provider. That provider receives the message and its context when the primary fails.

```yaml
auxiliary:
  memory_query_rewrite:
    provider: custom
    model: gpt-oss-120b
    base_url: https://api.cerebras.ai/v1
    api_key: ""
    timeout: 10
    extra_body: {}
    key_env: CEREBRAS_API_KEY
    fallback_chain:
      - provider: custom
        model: accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast
        base_url: https://api.fireworks.ai/inference/v1
        key_env: FIREWORKS_API_KEY
        timeout: 10
```

- `provider`: Selects the provider adapter. `custom` uses an OpenAI-compatible endpoint such as Cerebras.
- `model`: Names the model served by that provider.
- `base_url`: Sets the provider endpoint.
- `api_key`: Holds an optional inline key. Prefer `key_env`.
- `timeout`: Sets the request timeout in seconds.
- `extra_body`: Adds optional fields to the request body.
- `key_env`: Names the environment variable that holds the provider key.
- `fallback_chain`: Lists alternate routes in order. Each entry supplies its own `provider`, `model`, `base_url`, `key_env`, and `timeout` here.

If you switch providers, update `provider`, `model`, `base_url`, and `key_env` together. Replace the fallback entries too, or set `fallback_chain: []` to disable them.

## How it works

The hook picks one of three paths for each eligible human turn:

- **Opening message, up to 1,800 characters:** Hermes searches with the message as written. There is no earlier conversation to resolve, so the plugin makes no model request.
- **Later message, up to 1,800 characters:** The model writes one plain sentence that names the task and its subject. It sees shortened earlier exchanges, which show what “it” or “approved” refers to.
- **Longer message:** The model condenses the message into a dense search phrase, with the full exchanges as context.

A rewrite request can also include matching snippets from local history.

The provider receives that context. The plugin reads local history without changing it and redacts sensitive matches before including them.

Hermes validates the result for the current turn and shares it with its consumers. The rewrite does not carry over to the next turn.

## Tests

From the Hermes Agent Oren checkout, prepare the isolated environment and define `gate` as shown in the [test recipe](docs/reference.md#run-the-tests). Then run both suites:

```bash
gate "$PLUGIN/tests/test_retrieval.py" -j 1 --file-retries 0 -- -p no:cacheprovider
gate "$PLUGIN/evals/query-expansion/tests/test_harness.py" -j 1 --file-retries 0 -- -p no:cacheprovider \
  --confcutdir="$PLUGIN/evals/query-expansion/tests"
```

## License

[MIT](LICENSE).
