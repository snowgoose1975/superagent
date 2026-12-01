# School API operation

Set `SCHOOL_API_KEY` in the project `.env` using [the template](../.env.example). The launcher starts school planning and appends the gateway host to `no_proxy` and `NO_PROXY`. Keep the real key on the authorized machine.

```bash
bash run-task.sh ../task/in_vehicle_coupon_recommendation
```

For a direct development run:

```bash
no_proxy=aigc-api.hkust-gz.edu.cn \
.venv/bin/python main.py run --config configs/coupon.json --planner school \
  --llm-config configs/school-api.json --llm-max-calls 1 --llm-budget-rmb 0.10
```

The gateway validates the HTTPS host and endpoint, attaches the key for the request, and accounts for calls in a per-session ledger and the persistent task ledger, when configured. Authoring or reviewing a task never requires sending the test partition. Optional B analysis shares the same gateway and budget with A. [B analysis](b-llm-upgrades.md) · [Budget](task-budget.md)

## Response handling

- A valid bounded plan can produce a validation experiment. Rejected structured plans may use a local fallback for the affected round.
- Performance mode can resume school planning after one settled empty reply. If the fallback sequence continues, the controller may switch to local search as recorded in the session summary.
- Unknown provider usage stops the session and keeps its reservation charged. The gateway checks call limits, remaining budget, provider token bounds, and successful ledger settlement.
- A rules decision, mock response, and actual school request have distinct sources in the summary and history.

The nonsecret endpoint, model alias, reference price and bounds live in [school-api.json](../configs/school-api.json). Session metadata and `calls.jsonl` record request attempts, token counts, and estimated cost while keeping raw prompts, response bodies, and credentials out of the ledger. Reports use project reference prices. The service alias and the provider's actual invoice require separate verification by the institution.

Set `max_input_bytes` for UTF-8 payload preflight and `max_input_tokens` for the reservation and reported input token ceiling. A configuration with only the legacy token setting uses it as its default byte limit as well.

The submission launcher uses B `auto`: recognized, validated inputs do not use
B API calls; unrecognized layouts or explicit task documents use LLM analysis.
The supplied request timeout is 300 seconds to allow reasoning and a JSON answer
within the 16,384-token output allowance. Timeouts retain unknown usage and stop
the session; a longer allowance does not authorize clearing existing ledgers.

The supplied configuration sets `max_tokens` to 16,384, which is also the gateway's maximum permitted output allowance. This is four times the previous 4,096-token allowance: reasoning tokens can exhaust the smaller allowance before the provider emits a JSON answer. Reservations use the configured ceiling, while settlement uses the actual reported input and output token counts, including reasoning tokens reported as output. The RMB 20 task budget and request count limits still apply. Raising the ceiling does not guarantee that a provider will finish an answer within it.
