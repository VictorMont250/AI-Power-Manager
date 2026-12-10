# RL Agent Action Decisions

## Purpose and status

This document records the action-space and decoder decisions supplied for the
RL Agent and compares them with the authoritative
[`MVP_REQUIREMENTS.md`](../../MVP_REQUIREMENTS.md). It does not change or
supersede the MVP.

The internal RL action-space design below is agreed for `action-space-v1`.
This does not approve or replace the public command contract. The MVP still
marks shared room/action details and command semantics **OPEN** until the
relevant owners confirm them. A standalone internal action decoder is
implemented, but it is not wired to `SmartHomeEnv` or an authoritative
simulator.

Classification:

- **Confirmed by MVP:** explicitly required or settled by the MVP.
- **Compatible proposal not explicitly specified by MVP:** does not contradict
  the MVP, but the MVP does not approve the detail.
- **Conflicts with MVP:** directly contradicts an MVP requirement.
- **Still unresolved:** the MVP leaves the decision open or it needs a separate
  contract decision.

## Decision-by-decision review

| Decision | MVP classification | Notes |
|---|---|---|
| The policy controls lighting and HVAC only. | **Confirmed by MVP** | The policy must not directly set indoor/outdoor temperature, time, occupancy, energy consumption, bills, or comfort scores (MVP §4). |
| Controlled rooms are `living` and `bedroom`. | **Compatible proposal not explicitly specified by MVP** | These are used by the API and proposed by the MVP for its two-room house. The MVP still requires canonical room IDs to be confirmed in the shared contract (MVP §§3, 10). |
| Lighting has binary `off`/`on` states. | **Compatible proposal not explicitly specified by MVP** | The MVP describes a light state and shows boolean `lightOn` values. It does not separately approve the public lighting command schema. |
| HVAC modes are `off`, `heat`, `cool`, and `auto`. | **Compatible proposal not explicitly specified by MVP** | These modes appear in the MVP's proposed PPO encoding. Final public command semantics remain subject to approval (MVP §4). |
| The internal setpoint choices are 16–28 °C in 0.5 °C increments. | **Compatible proposal not explicitly specified by MVP** | This is selected for `action-space-v1`. The API enforces the 16–28 °C bounds but no increment; the MVP leaves both range and increment open (MVP §§4, 10). The integration draft proposes 1 °C steps, but also leaves that proposal open. |
| When HVAC mode is `off`, ignore the internal setpoint and decode the target as `None`. | **Compatible proposal not explicitly specified by MVP** | The API accepts a `set_hvac` command without `targetC` for any mode. Omit `targetC` from an outgoing API command rather than sending `null`; public `requestedState` null/omission semantics still need agreement. |
| In `heat`, `cool`, and `auto`, the action has one setpoint choice. | **Compatible proposal not explicitly specified by MVP** | This is part of the fixed internal action space. The API permits an optional target for all modes; the integration draft presents `targetC` as a number. Confirm public command requiredness before finalizing the decoder. |
| In `auto`, the HVAC system chooses heating or cooling around the requested target. | **Compatible proposal not explicitly specified by MVP** | The current API simulator uses the requested/default target with a 0.5 °C deadband. Treat this as the working behavior only if the API simulation core is confirmed as the authoritative simulator. |
| Occupancy-aware comfort and energy-saving priorities belong to policy/reward design, not decoder rules. | **Compatible proposal not explicitly specified by MVP** | The policy may issue device commands, while reward is separate from simulator state and evaluation metrics. Exact reward criteria remain open (MVP §§2, 5, 10). |
| Use the six-component factorized `MultiDiscrete` space and fixed ordering documented below. | **Compatible proposal not explicitly specified by MVP** | This instantiates the MVP's proposed light/mode/setpoint branches. It is an RL-internal schema, not a public command encoding (MVP §4). Installed SB3 PPO compatibility was smoke-tested with the exact space. |
| Map categorical indexes explicitly and preserve the raw PPO action. | **Compatible proposal not explicitly specified by MVP** | The concrete mapping is fixed internally below. The MVP requires retaining the raw action but leaves its encoding policy-specific (MVP §4). |
| Preserve the raw PPO action for traceability. | **Confirmed by MVP** | The MVP says the raw PPO action should be saved with the decision (MVP §4). |
| Deterministically translate the raw action using current controls. | **Compatible proposal not explicitly specified by MVP** | This is the requested decoder behavior and fits the proposed action/decision boundary. The exact internal encoding remains policy-specific (MVP §4). |
| Produce complete requested state and only changed-control commands; no command for a no-op. | **Compatible proposal not explicitly specified by MVP** | Implemented as the RL decoder's internal output, selected as the integration fallback because the draft does not define this shape. It matches the MVP's proposed convention, which still requires shared approval (MVP §4 and its command-handling requirements). |
| Reject invalid and out-of-range public commands and record their rejection. | **Confirmed by MVP** | This is required by MVP §§4 and 9. Backend command validation remains separate from RL decoding. |
| Reject invalid raw PPO actions without clamping or silently correcting them. | **Compatible proposal not explicitly specified by MVP** | This is the requested RL-internal validation behavior; MVP acceptance criteria specifically require rejection of invalid/out-of-range commands. |
| Keep decoding separate from validation and simulator execution. | **Compatible proposal not explicitly specified by MVP** | The separation matches component ownership: the policy recommends commands; Backend validates/applies them and the simulator owns transitions (MVP §§2, 4). |
| Initially validate action dimensions, categorical values, and setpoint range/increments. | **Compatible proposal not explicitly specified by MVP** | This is a reasonable RL-internal validation scope, but it does not replace the required rejection of invalid public commands by the Backend. |
| Limit the initial decoder to the controlled training environment rather than hypothetical external inputs. | **Compatible proposal not explicitly specified by MVP** | Keep the decoder focused, while still explicitly rejecting malformed or invalid actions at its boundary. |

**Direct conflicts with the MVP:** None of the internal action-space choices
directly contradict the MVP's proposed action boundary. The exact encoding,
range, increment, and public command behavior remain open in the MVP and must
not be represented as already approved shared contracts.

## RL Action-Space Specification

### Internal schema: `action-space-v1`

This is the agreed, RL-internal action representation. It is not the
backend-facing `policy-decision-v1` command format.

Use Gymnasium `MultiDiscrete` with six categorical components:

```python
MultiDiscrete([2, 4, 25, 2, 4, 25])
```

Component order:

| Index | Component | Cardinality | Integer mapping |
|---:|---|---:|---|
| 0 | `living_light` | 2 | `0 = off`, `1 = on` |
| 1 | `living_hvac_mode` | 4 | `0 = off`, `1 = heat`, `2 = cool`, `3 = auto` |
| 2 | `living_setpoint` | 25 | Index `i` maps to `16.0 + 0.5 * i` °C, for `i = 0..24` |
| 3 | `bedroom_light` | 2 | `0 = off`, `1 = on` |
| 4 | `bedroom_hvac_mode` | 4 | `0 = off`, `1 = heat`, `2 = cool`, `3 = auto` |
| 5 | `bedroom_setpoint` | 25 | Index `i` maps to `16.0 + 0.5 * i` °C, for `i = 0..24` |

The setpoint categories therefore map from 16 °C through 28 °C inclusive in
0.5 °C steps. Keep the setpoint component present when the HVAC mode is
`off`; ignore that component during decoding and represent the internal
requested target as `None`.

Validate an action before decoding: require exactly six integer components,
each within its corresponding `MultiDiscrete` bounds. Reject invalid actions;
do not clamp, coerce, or substitute values. Preserve the raw PPO action with
the decoded decision for traceability.

### Compatibility and verification

- **MVP:** The six branches follow the MVP's proposed per-room light, HVAC
  mode, and setpoint `MultiDiscrete` structure. The MVP leaves exact encoding
  and setpoint range/increment open, so this specification resolves the
  internal RL choice but does not by itself approve the shared public contract
  or authorize baseline training.
- **Backend API:** The API uses `living` and `bedroom`, modes
  `off | heat | cool | auto`, and accepts numeric targets from 16–28 °C.
  Its validator does not enforce a setpoint increment. The 0.5 °C internal
  grid is within those bounds. Omitting `targetC` is accepted for all modes;
  sending `targetC: null` is rejected.
- **Simulator behavior:** The API simulation core uses its effective
  occupancy/time-based setpoint when a command omits a target. Its `auto`
  mode changes heating/cooling around the target with a 0.5 °C deadband.
  Confirm that this API simulation core is the authoritative simulator before
  treating those behaviors as the shared simulator contract.
- **Integration draft:** `Integration_Contract_Draft_v1.md` proposes 16–28 °C
  in 1 °C steps and shows `targetC` as a number. Its increment is explicitly
  still open; this internal 0.5 °C design differs from that draft proposal.
  The draft does not define the complete `requestedState` plus changed-only
  `commands` wrapper.
- **Stable-Baselines3:** Installed version 2.9.2 successfully constructed and
  trained PPO for one smoke-test step using this exact `MultiDiscrete` shape.
  This verifies library compatibility, not environment or simulator
  integration.
- **Current RL implementation:** `SmartHomeEnv` retains a `Discrete(1)`
  placeholder by default for compatibility. It can be explicitly configured
  with the documented `MultiDiscrete`, the standalone decoder, an observation
  mapper, and the development mock. This local integration does not make the
  mock authoritative or settle the public command contract.
  [`src/decode/action_decoder.py`](src/decode/action_decoder.py) still returns
  recommendations only; the mock applies them under its documented provisional
  interface.

### Public integration boundary (separate from `action-space-v1`)

The raw indexes above must be decoded to named room controls; they must never
be sent as public commands. The selected fallback is a complete requested
control state plus commands for changed controls only, with an empty command
list for a no-op. The decoder must not execute commands, mutate simulator
state, or claim that a command was accepted/applied.

For an HVAC command in `off` mode, omit `targetC` rather than serializing
`None` as JSON `null`. The public `requestedState` representation for an
off-mode target remains undefined; its field omission/null behavior needs
contract approval. For active modes, include the selected target in the
decoded command so the requested policy setpoint is explicit. Confirm this
against the shared contract because the API currently allows omission.

The API command validator currently reduces commands into per-room values;
repeated commands for the same control overwrite earlier values rather than
being rejected. The decoder should emit at most one command per control and
must not rely on that API implementation behavior as the agreed conflict
policy.

## Remaining decisions and dependencies

1. **Shared public contract:** Backend and Simulator/environment owners must
   confirm canonical room IDs and exact `policy-decision-v1` fields, including
   how an off-mode target is represented.
2. **Setpoint contract:** Project/Backend and Simulator/environment owners
   must approve whether the public action contract adopts the API's 16–28 °C
   bounds with the RL-internal 0.5 °C grid. The API does not enforce a grid;
   the integration draft's 1 °C proposal is still open.
3. **Target requiredness:** Backend and Simulator/environment owners must
   confirm whether active HVAC commands require `targetC`; the API allows it
   to be omitted for all modes, while the integration draft presents it as a
   number.
4. **Simulator authority:** Simulator/environment and Backend must identify
   the authoritative implementation and publish its maintained reset/step
   contract. The API simulation core has mode behavior but is not yet wired to
   the RL Agent's simulator protocol.
5. **Command semantics:** Backend and Simulator/environment owners must
   approve full-state plus changed-only commands, no-op behavior, duplicate
   and conflicting-command handling, and idempotency (MVP §§4, 10.1, 10.3).
6. **Validation boundary:** Confirm error/reporting ownership. RL validation
   of internal action values does not replace Backend validation and recording
   of rejected public commands.

## Existing implementation and documentation discrepancies

- `SmartHomeEnv` retains its placeholder `Discrete(1)` default and generic
  action-translator callback. It also accepts an explicit action space; the
  development integration wires the documented `MultiDiscrete` space:
  [`smart_home_env.py`](src/env/smart_home_env.py).
- [`src/decode/action_decoder.py`](src/decode/action_decoder.py) implements the
  internal decoder, which is wired through the explicit development
  configuration with [`src/env/mock_simulator.py`](src/env/mock_simulator.py).
  No authoritative simulator integration exists.
- The API README documents `targetC` as optional within 16–28 °C, and the API
  validator enforces the inclusive bounds but no increment
  ([`README.md`](../API/README.md), [`api.py`](../API/api.py)). Evaluation
  documentation uses 16–28 °C with 1 °C steps, while the RL architecture
  labels 15–30 °C at 0.5 °C as a temporary development assumption. These
  increment/range assumptions are not approved by the MVP. Use 16–28 °C as
  the current API reference; confirm the shared range and increment before
  freezing the action schema.
- The API accepts an omitted `targetC` for every HVAC mode; the integration
  draft lists `targetC` as a number and even shows it on an `off` command.
  Neither source establishes approved mode-specific requiredness. The decoder
  includes the selected target for active modes and omits it for `off`, pending
  confirmation from the Backend and Simulator/environment owners.
- An older [`Integration_Contract_Draft_v1.md`](Integration_Contract_Draft_v1.md)
  says the internal action is “currently” `MultiDiscrete`. The development
  setup uses that internal space explicitly, but the default environment
  remains on its placeholder space; the draft remains non-authoritative.
