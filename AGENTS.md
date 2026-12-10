# Repository Development Guidance

## Authoritative requirements

[`MVP_REQUIREMENTS.md`](MVP_REQUIREMENTS.md) is the authoritative source for
MVP scope, component responsibilities, shared contracts, and acceptance
criteria across the repository.

- Read it before implementing or changing application, API, agent, evaluation,
  or frontend behavior.
- If older documentation or existing code conflicts with it, follow
  `MVP_REQUIREMENTS.md` for intended behavior and update the conflicting
  documentation when that area is in scope.
- Treat items explicitly marked **OPEN** as undecided. Do not silently turn a
  proposed value or example into an approved requirement; identify the
  decision needed before depending on it.
- Keep schemas and component boundaries consistent with the requirements.
  Update directly affected documentation and tests when an approved contract
  changes.

## Implementation sequence

Follow the delivery sequence in section 11 of `MVP_REQUIREMENTS.md`. Begin
with contract alignment before implementing dependent training, evaluation,
backend, or frontend integration. For API work, first reconcile the existing
API documentation and behavior with the MVP requirements, then establish and
document the API standards against those approved contracts.

## General development rules

- Make focused changes that preserve unrelated working behavior.
- Keep ownership boundaries from section 2 of `MVP_REQUIREMENTS.md`: the
  simulator owns state transitions; the backend/session runner owns evaluation
  and demo orchestration; the frontend controls sessions and presents updates.
- Validate external inputs and report invalid data or commands explicitly.
- Add or update focused tests for behavior changed by the implementation.
- Do not commit, push, or merge without explicit authorization.

More specific `AGENTS.md` files may add component-specific instructions, but
must not override the MVP requirements or this repository-wide guidance.
