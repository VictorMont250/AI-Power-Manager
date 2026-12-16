import { z } from "zod";

/**
 * Contract for a live demo session.
 *
 * Source: MVP_REQUIREMENTS.md (house-state-v1, policy-decision-v1, demo-step-v1).
 * Approved and proposed fields are tracked in MVP_REQUIREMENTS.md. When a
 * contract changes, update the schema here and the inferred types follow.
 */

/* ---------- rooms and HVAC ---------- */

export const RoomIdSchema = z.enum(["living", "bedroom"]);
export type RoomId = z.infer<typeof RoomIdSchema>;
export const ROOM_IDS: readonly RoomId[] = RoomIdSchema.options;

export const HvacModeSchema = z.enum(["off", "heat", "cool", "auto"]);
export type HvacMode = z.infer<typeof HvacModeSchema>;

/* ---------- house-state-v1: the state the policy sees ---------- */

export const RoomStateSchema = z.object({
  occupied: z.boolean(),
  indoorTempC: z.number(),
  lightOn: z.boolean(),
  hvac: z.object({
    mode: HvacModeSchema,
    targetC: z.number(),
    running: z.boolean(),
  }),
});
export type RoomState = z.infer<typeof RoomStateSchema>;

export const HouseStateSchema = z.object({
  schemaVersion: z.literal("house-state-v1"),
  simulation: z.object({
    step: z.number().int().nonnegative(),
    timestamp: z.string().datetime({ offset: true }), // ISO 8601 with UTC offset
    timeZone: z.string(),
    timeStepMinutes: z.number().int().positive(),
    outdoorTempC: z.number(),
  }),
  // Optional until the teams approve price as an observation.
  electricity: z
    .object({ pricePerKwh: z.number(), currency: z.string() })
    .optional(),
  household: z.object({ anyoneHome: z.boolean() }),
  rooms: z.object({
    living: RoomStateSchema,
    bedroom: RoomStateSchema,
  }),
});
export type HouseState = z.infer<typeof HouseStateSchema>;

/* ---------- commands and policy-decision-v1 ---------- */

const ActiveHvacModeSchema = z.enum(["heat", "cool", "auto"]);
const SetLightCommandSchema = z.object({
  type: z.literal("set_light"),
  room: RoomIdSchema,
  on: z.boolean(),
});
// Keep range/grid checks server-side so rejected decisions remain traceable.
const SetHvacCommandSchema = z.union([
  z.object({
    type: z.literal("set_hvac"),
    room: RoomIdSchema,
    mode: ActiveHvacModeSchema,
    targetC: z.number(),
  }).strict(),
  z.object({
    type: z.literal("set_hvac"),
    room: RoomIdSchema,
    mode: z.literal("off"),
  }).strict(),
]);
export const CommandSchema = z.union([
  SetLightCommandSchema,
  SetHvacCommandSchema,
]);
export type Command = z.infer<typeof CommandSchema>;

const RequestedRoomSchema = z.union([
  z.object({
    lightOn: z.boolean(),
    hvacMode: ActiveHvacModeSchema,
    targetC: z.number(),
  }).strict(),
  // Normalize older replay traces that serialized an off target as null.
  z.object({
    lightOn: z.boolean(),
    hvacMode: z.literal("off"),
    targetC: z.null().optional(),
  }).strict().transform(({ lightOn, hvacMode }) => ({ lightOn, hvacMode })),
]);

export const PolicyDecisionSchema = z.object({
  schemaVersion: z.literal("policy-decision-v1"),
  policyVersion: z.string(),
  observationSchemaVersion: z.string(),
  deterministic: z.boolean(),
  rawAction: z.array(z.number()).optional(),
  // The complete state the policy wants. `commands` holds only the changes.
  requestedState: z.object({
    living: RequestedRoomSchema,
    bedroom: RequestedRoomSchema,
  }),
  commands: z.array(CommandSchema),
  rationale: z.string().optional(), // short plain-language reason from the policy
});
export type PolicyDecision = z.infer<typeof PolicyDecisionSchema>;

/* ---------- one simulation step (a step inside demo-run-v1) ---------- */

// Evaluation-only numbers from the simulator. Never part of the policy's observation.
export const OutcomeSchema = z.object({
  energy: z.object({
    lightingKwh: z.number(),
    heatingKwh: z.number(),
    coolingKwh: z.number(),
  }),
  totalKwh: z.number(),
  costIncrementCad: z.number(),
  comfort: z.object({
    living: z.number().nullable(), // null when the room is empty
    bedroom: z.number().nullable(),
  }),
});
export type Outcome = z.infer<typeof OutcomeSchema>;

// If any command is bad the backend rejects the whole decision.
export const ValidationSchema = z.object({
  status: z.enum(["ok", "rejected"]),
  errors: z.array(
    z.object({ index: z.number().int().nullable(), message: z.string() }),
  ),
  // Only on rejected steps: the failing commands with the reason for each.
  failedCommands: z
    .array(
      z.object({
        index: z.number().int().nullable(),
        command: z.unknown().nullable(),
        message: z.string(),
      }),
    )
    .optional(),
});
export type Validation = z.infer<typeof ValidationSchema>;

export const StepResultSchema = z.object({
  step: z.number().int().nonnegative(), // counts from 0 across the whole run
  state: HouseStateSchema, // exactly what the policy received
  decision: PolicyDecisionSchema, // what the policy asked for
  validation: ValidationSchema,
  // A rejected step applies nothing: nextState equals state and outcome is the
  // unchanged step's outcome. Neither is ever null.
  nextState: HouseStateSchema,
  outcome: OutcomeSchema,
});
export type StepResult = z.infer<typeof StepResultSchema>;

/* ---------- demo-run-v1: the backend's reply to POST /api/mvp/demo/run ---------- */

export const DemoRunSchema = z.object({
  schemaVersion: z.literal("demo-run-v1"),
  scenario: z.string(),
  seed: z.number().int(),
  seedEffects: z.record(z.string(), z.string()),
  startDate: z.string(),
  startDateSource: z.enum(["request", "seed"]),
  from: z.number().int().nonnegative(),
  count: z.number().int().positive(),
  totalSteps: z.number().int().positive(), // the real run length
  done: z.boolean(), // true when this window reaches the end of the run
  dataNotice: z.string(),
  policyVersion: z.string(),
  totals: z.object({ totalKwh: z.number(), costCad: z.number() }),
  steps: z.array(StepResultSchema),
});
export type DemoRun = z.infer<typeof DemoRunSchema>;

/* ---------- sessions and batched steps ---------- */

export const CreateSessionRequestSchema = z.object({
  policyVersion: z.string().min(1),
  scenarioId: z.string().min(1),
  seed: z.number().int(),
  // YYYY-MM-DD. Picks the season. Without it the backend derives a date from the seed.
  startDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
});
export type CreateSessionRequest = z.infer<typeof CreateSessionRequestSchema>;

export const SessionSchema = z.object({
  sessionId: z.string(),
  status: z.enum(["active", "stopped", "completed", "failed"]),
  policyVersion: z.string(),
  scenarioId: z.string(),
  seed: z.number().int(),
  startDate: z.string().optional(),
  totalSteps: z.number().int().positive().optional(), // filled in from the first batch
  dataNotice: z.string().optional(), // says where the data comes from; filled in from the first batch
});
export type Session = z.infer<typeof SessionSchema>;

// Reply to "give me steps from N". Asking by step number makes a retry safe.
export const StepsBatchSchema = z.object({
  sessionId: z.string(),
  fromStep: z.number().int().nonnegative(),
  steps: z.array(StepResultSchema),
  nextStep: z.number().int().nonnegative(),
  done: z.boolean(),
  totalSteps: z.number().int().positive().optional(),
  dataNotice: z.string().optional(),
});
export type StepsBatch = z.infer<typeof StepsBatchSchema>;

/* ---------- scenario list ---------- */

export const ScenarioListSchema = z.object({
  scenarios: z.array(
    z.object({ id: z.string(), name: z.string(), description: z.string() }),
  ),
});
export type ScenarioList = z.infer<typeof ScenarioListSchema>;

/* ---------- policy list ---------- */

export const PolicyListSchema = z.object({
  policies: z.array(
    z.object({
      policyVersion: z.string(),
      label: z.string(),
      description: z.string(),
      available: z.boolean().optional(),
      unavailableReason: z.string().optional(),
    }),
  ),
});
export type PolicyList = z.infer<typeof PolicyListSchema>;

/* ---------- app health ---------- */

export const HealthSchema = z.object({
  mode: z.enum(["mock", "backend"]),
  ok: z.boolean(),
});
export type Health = z.infer<typeof HealthSchema>;
