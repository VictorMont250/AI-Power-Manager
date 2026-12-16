import { z } from "zod";
import {
  HouseStateSchema,
  PolicyDecisionSchema,
  ValidationSchema,
} from "@/types/simulation";

export const EvaluationReplayStepSchema = z.object({
  step: z.number().int().nonnegative(),
  observation: z.array(z.number()),
  state: HouseStateSchema,
  decision: PolicyDecisionSchema,
  validation: ValidationSchema,
  nextState: HouseStateSchema,
  outcome: z.object({
    reward: z.number(),
    energyKwh: z.number().nullable(),
    energyCostCad: z.number().nullable(),
    rewardComponents: z.record(z.string(), z.unknown()),
  }),
  transitionInfo: z.record(z.string(), z.unknown()),
});
export type EvaluationReplayStep = z.infer<typeof EvaluationReplayStepSchema>;

export const EvaluationTrajectoryBatchSchema = z.object({
  schemaVersion: z.literal("evaluation-trajectory-v1"),
  policyVersion: z.string(),
  scenario: z.string(),
  seed: z.number().int(),
  scorecard: z.record(z.string(), z.unknown()),
  fromStep: z.number().int().nonnegative(),
  nextStep: z.number().int().nonnegative(),
  totalSteps: z.number().int().nonnegative(),
  done: z.boolean(),
  dataNotice: z.string(),
  steps: z.array(EvaluationReplayStepSchema),
});
export type EvaluationTrajectoryBatch = z.infer<
  typeof EvaluationTrajectoryBatchSchema
>;

export const EvaluationStepsBatchSchema = z.object({
  sessionId: z.string(),
  fromStep: z.number().int().nonnegative(),
  steps: z.array(EvaluationReplayStepSchema),
  nextStep: z.number().int().nonnegative(),
  totalSteps: z.number().int().positive(),
  done: z.boolean(),
  dataNotice: z.string(),
});
export type EvaluationStepsBatch = z.infer<typeof EvaluationStepsBatchSchema>;
