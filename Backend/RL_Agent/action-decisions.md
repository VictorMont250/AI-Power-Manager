# RL Agent Action Decisions

## Purpose and status

This document records the action-space and decoder decisions supplied for the
RL Agent and compares them with the authoritative
[`MVP_REQUIREMENTS.md`](../../MVP_REQUIREMENTS.md). It does not change or
supersede the MVP.

The internal RL action-space design below is approved as `action-space-v1` in
MVP section 4. It does not approve or replace the public command contract.
Backend and Simulator/environment confirmations remain required for public
room IDs, command fields, target requiredness, update semantics, and the
authoritative simulator interface. The decoder is used through explicit
injection in the development mock integration; it is not the default
`SmartHomeEnv` translator and is not connected to an authoritative simulator.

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
| Internal room order is `living` then `bedroom`. | **Confirmed for `action-space-v1`; public canonical IDs remain open** | MVP §4 now names the internal components. Backend and Simulator/environment must still confirm public `house-state-v1` and command room IDs (MVP §§3, 10). |
| Internal lighting values are `0 = off`, `1 = on`. | **Confirmed by MVP for `action-space-v1`** | This does not by itself approve the wire-level lighting command schema. |
| Internal HVAC values are `0 = off`, `1 = heat`, `2 = cool`, `3 = auto`. | **Confirmed by MVP for `action-space-v1`** | Physical mode behavior and public command requirements remain simulator/backend matters. |
| Internal setpoint choices are 16–28 °C in 0.5 °C increments. | **Confirmed by MVP for `action-space-v1`** | API bounds match but its validator does not enforce the grid. Public validation and simulator acceptance still need confirmation. |
| When internal HVAC mode is `off`, ignore its setpoint and decode the target as `None`. | **Confirmed by MVP for `action-space-v1`** | Public `requestedState` serialization remains unresolved; API rejects JSON `null` but accepts omission. |
| In internal `heat`, `cool`, and `auto` modes, the action has one setpoint choice. | **Confirmed by MVP for `action-space-v1`** | Public command target requiredness remains open; the API currently accepts omission for all modes. |
| The internal action contains an `auto` category. | **Confirmed by MVP for `action-space-v1`; simulator behavior unresolved** | API deadband behavior is prototype evidence only, pending Simulator/environment confirmation. |
| Occupancy-aware comfort and energy-saving priorities belong to policy/reward design, not decoder rules. | **Compatible proposal not explicitly specified by MVP** | The policy may issue device commands, while reward is separate from simulator state and evaluation metrics. Exact reward criteria remain open (MVP §§2, 5, 10). |
| Use the six-component factorized `MultiDiscrete` space and fixed ordering documented below. | **Confirmed by MVP for `action-space-v1`** | It is an RL-internal schema, not a public command encoding. Installed SB3 PPO compatibility was smoke-tested with the exact space. |
| Map categorical indexes explicitly and preserve the raw PPO action. | **Confirmed by MVP for the internal mappings; raw-action traceability confirmed** | MVP §4 requires saving the raw action with the decision. |
| Preserve the raw PPO action for traceability. | **Confirmed by MVP** | The MVP says the raw PPO action should be saved with the decision (MVP §4). |
| Deterministically translate the raw action using current controls. | **Implemented internal behavior; public mapping still pending** | The decoder uses the approved `action-space-v1` and current controls. Public serialization and command-update semantics still require Backend/Simulator approval. |
| Produce complete requested state and only changed-control commands; no command for a no-op. | **Implemented internally; public convention still requires approval** | The decoder emits this shape. MVP §4 presents the public convention as proposed and requires Backend/Simulator approval, idempotency, and duplicate/conflict rules. |
| Reject invalid and out-of-range public commands and record their rejection. | **Confirmed by MVP** | This is required by MVP §§4 and 9. Backend command validation remains separate from RL decoding. |
| Reject invalid raw PPO actions without clamping or silently correcting them. | **Compatible proposal not explicitly specified by MVP** | This is the requested RL-internal validation behavior; MVP acceptance criteria specifically require rejection of invalid/out-of-range commands. |
| Keep decoding separate from validation and simulator execution. | **Compatible proposal not explicitly specified by MVP** | The separation matches component ownership: the policy recommends commands; Backend validates/applies them and the simulator owns transitions (MVP §§2, 4). |
| Initially validate action dimensions, categorical values, and setpoint range/increments. | **Compatible proposal not explicitly specified by MVP** | This is a reasonable RL-internal validation scope, but it does not replace the required rejection of invalid public commands by the Backend. |
| Limit the initial decoder to the controlled training environment rather than hypothetical external inputs. | **Compatible proposal not explicitly specified by MVP** | Keep the decoder focused, while still explicitly rejecting malformed or invalid actions at its boundary. |

**Direct conflicts with the MVP:** None identified. Internal `action-space-v1`
is approved in MVP §4. Public command semantics and the authoritative
simulator boundary remain unresolved.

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

- **MVP:** The six branches, integer mappings, ordering, and 16–28 °C /
  0.5 °C grid are approved as RL-internal `action-space-v1`. This does not
  approve the public command schema or authorize training before the remaining
  simulator, reward, safety, and training-permission dependencies are resolved.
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
  in 1 °C steps and shows `targetC` as a number. This non-authoritative draft
  differs from the approved internal 0.5 °C design. It does not define the
  complete `requestedState` plus changed-only `commands` wrapper.
- **Stable-Baselines3:** Installed version 2.9.2 successfully constructed and
  trained PPO for one smoke-test step using this exact `MultiDiscrete` shape.
  This verifies library compatibility, not environment or simulator
  integration.
- **Current RL implementation:** `SmartHomeEnv` uses the documented
  `MultiDiscrete` as its default action space. The decoder, observation mapper,
  and development mock still require explicit injection. This development
  configuration does not make the mock authoritative or settle the public
  command contract.
  [`rl_agent/decode/action_decoder.py`](rl_agent/decode/action_decoder.py) still returns
  recommendations only; the mock applies them under its documented provisional
  interface.

### Public integration boundary (separate from `action-space-v1`)

The raw indexes above must be decoded to named room controls; they must never
be sent as public commands. Proposed public v1 output is a complete requested
control state plus changed-only commands; an empty command list means no
change. Backend and Simulator/environment still need to approve this update
convention, idempotency, and duplicate/conflict handling. The decoder must not
execute commands, mutate simulator state, or claim that a command was
accepted/applied.

The current decoder emits `targetC` for `heat`, `cool`, and `auto`, and omits
it for `off`. Proposed public v1 mirrors this: target required for active
modes, omitted in the command and `requestedState` for `off` (never JSON
`null`). This is not yet a shared-team decision. The API accepts omission for
all modes and rejects JSON `null`; Backend and Simulator/environment must
confirm mode-specific requiredness, serialization, and acceptance of the
internal 0.5 °C grid.

The API command validator currently overwrites earlier repeated commands for
the same control. That prototype behavior is not an approved conflict policy.
The proposed safe public rule is to reject duplicates/conflicts for the same
room/control atomically rather than use ordering/last-command-wins. Backend
and Simulator/environment must approve this rule. The RL decoder emits at
most one command per room/control.

## Remaining decisions and dependencies

1. **Public state and room IDs:** Backend and Simulator/environment must
   confirm canonical public room IDs and exact shared state/decision fields.
2. **Public target validation:** Confirm public validation accepts the
   internal 16–28 °C, 0.5 °C grid. API bounds match but its validator does not
   enforce increments; the integration draft's 1 °C step is not approval.
3. **Mode-specific targets:** Confirm whether public active-mode commands
   require `targetC` and whether `off` omits it from both command and requested
   state. API omission/null behavior is implementation evidence, not agreement.
4. **Authoritative simulator:** Simulator/environment and Backend must deliver
   the maintained implementation and confirm reset/step types, cadence,
   termination/truncation, and error behavior.
5. **Command update semantics:** Approve complete-state plus changed-only
   commands, empty-list no-op behavior, idempotency, and duplicate/conflict
   policy (MVP §§4, 10).
6. **Validation boundary:** Backend owns public validation and structured
   rejection. Invalid commands must be rejected atomically before a simulator
   transition (MVP §4).

## Existing implementation and documentation discrepancies

- `SmartHomeEnv` defaults to the config-backed `action-space-v1`
  `MultiDiscrete`, but its action translator remains identity unless injected.
  The decoder, observation mapper, and mock are wired through explicit
  development configuration:
  [`smart_home_env.py`](rl_agent/env/smart_home_env.py).
- [`rl_agent/decode/action_decoder.py`](rl_agent/decode/action_decoder.py) implements the
  internal decoder, which is wired through the explicit development
  configuration with [`rl_agent/env/mock_simulator.py`](rl_agent/env/mock_simulator.py).
  No authoritative simulator integration exists.
- The API README documents `targetC` as optional within 16–28 °C, and the API
  validator enforces the inclusive bounds but no increment
  ([`README.md`](../API/README.md), [`api.py`](../API/api.py)). Evaluation
  documentation and the integration draft use 1 °C steps; these are not the
  approved internal schema. Internal `action-space-v1` is 16–28 °C at 0.5 °C;
  public enforcement of that grid remains to be confirmed.
- The API accepts an omitted `targetC` for every HVAC mode; the integration
  draft lists `targetC` as a number and originally showed it on an `off`
  command. Neither source establishes approved mode-specific requiredness.
  The proposed public behavior follows the decoder (active target required,
  `off` omitted) but requires Backend/Simulator approval.
- [`Integration_Contract_Draft_v1.md`](Integration_Contract_Draft_v1.md)
  remains non-authoritative. Its 1 °C increment and target-bearing `off`
  example are draft proposals, not the approved internal schema or public
  contract.
