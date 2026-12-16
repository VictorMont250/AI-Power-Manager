"use client";

import { create } from "zustand";
import {
  createSession,
  getPolicySteps,
  getRunTrajectory,
  getSteps,
} from "@/lib/api";
import type { EvaluationReplayStep } from "@/types/evaluation";
import type { CreateSessionRequest, Session, StepResult } from "@/types/simulation";

const BATCH_SIZE = 24; // steps requested per call
const PREFETCH_AHEAD = 12; // fetch the next batch when fewer steps than this are buffered ahead
const MAX_FRAME_SECONDS = 0.25; // ignore long gaps, for example a hidden browser tab

type Status = "idle" | "loading" | "ready" | "error";
type PlaybackSource =
  | { kind: "session"; policyVersion: string }
  | { kind: "evaluation"; runId: string }
  | null;
export type PlaybackStep = StepResult | EvaluationReplayStep;

export const isEvaluationReplayStep = (
  step: PlaybackStep,
): step is EvaluationReplayStep => "energyKwh" in step.outcome;

export type PlaybackState = {
  status: Status;
  error: string | null;
  session: Session | null;
  source: PlaybackSource;
  steps: PlaybackStep[]; // every step fetched so far, in order
  cursor: number; // index into `steps` of the step on screen
  playing: boolean;
  speed: number; // steps per second
  done: boolean; // the backend has no more steps
  fetching: boolean;
  acc: number; // fraction of the next step already elapsed

  start: (req: CreateSessionRequest) => Promise<void>;
  startEvaluationRun: (runId: string) => Promise<void>;
  /** Back to an empty screen. Pages call this on the way in or out so one page never shows another page's run. */
  reset: () => void;
  fetchMore: () => Promise<void>;
  play: () => void;
  pause: () => void;
  setSpeed: (stepsPerSecond: number) => void;
  seek: (index: number) => void;
  stepOnce: () => void;
  /** Call once per frame with the seconds since the last frame. */
  tick: (deltaSeconds: number) => void;
};

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e));

export const usePlayback = create<PlaybackState>((set, get) => ({
  status: "idle",
  error: null,
  session: null,
  source: null,
  steps: [],
  cursor: 0,
  playing: false,
  speed: 2,
  done: false,
  fetching: false,
  acc: 0,

  reset: () =>
    set({
      status: "idle",
      error: null,
      session: null,
      source: null,
      steps: [],
      cursor: 0,
      playing: false,
      done: false,
      fetching: false,
      acc: 0,
    }),

  start: async (req) => {
    set({
      status: "loading",
      error: null,
      session: null,
      source: { kind: "session", policyVersion: req.policyVersion },
      steps: [],
      cursor: 0,
      playing: false,
      done: false,
      fetching: false,
      acc: 0,
    });
    try {
      const session = await createSession(req);
      set({ session });
      await get().fetchMore();
      if (get().session?.sessionId !== session.sessionId) return; // replaced meanwhile
      if (get().steps.length === 0) {
        set({ status: "error", error: get().error ?? "No steps were returned" });
        return;
      }
      set({ status: "ready" });
    } catch (e) {
      set({ status: "error", error: messageOf(e) });
    }
  },

  startEvaluationRun: async (runId) => {
    const source = { kind: "evaluation" as const, runId };
    set({
      status: "loading",
      error: null,
      session: null,
      source,
      steps: [],
      cursor: 0,
      playing: false,
      done: false,
      fetching: false,
      acc: 0,
    });
    try {
      const batch = await getRunTrajectory(runId, 0, BATCH_SIZE);
      const currentSource = get().source;
      if (currentSource?.kind !== "evaluation" || currentSource.runId !== runId) return;
      if (batch.fromStep !== 0 || batch.nextStep !== batch.steps.length) {
        throw new Error("Evaluation trajectory returned an invalid first page");
      }
      if (batch.steps.length === 0 || batch.totalSteps === 0) {
        set({
          status: "error",
          error: "This evaluation has no recorded steps.",
        });
        return;
      }
      const session: Session = {
        sessionId: `evaluation_${runId}`,
        status: "completed",
        policyVersion: batch.policyVersion,
        scenarioId: batch.scenario,
        seed: batch.seed,
        totalSteps: batch.totalSteps,
        dataNotice: batch.dataNotice,
      };
      set({
        status: "ready",
        error: null,
        session,
        steps: batch.steps,
        done: batch.done,
      });
    } catch (e) {
      const currentSource = get().source;
      if (currentSource?.kind !== "evaluation" || currentSource.runId !== runId) return;
      set({ status: "error", error: messageOf(e) });
    }
  },

  fetchMore: async () => {
    const { session, source, steps, done, fetching } = get();
    if (!session || !source || done || fetching) return;
    set({ fetching: true });
    try {
      const batch =
        source.kind === "evaluation"
          ? await getRunTrajectory(source.runId, steps.length, BATCH_SIZE)
          : source.policyVersion === "rule-baseline-mvp-001"
            ? await getSteps(session.sessionId, steps.length, BATCH_SIZE)
            : await getPolicySteps(session.sessionId, steps.length, BATCH_SIZE);
      if (get().session?.sessionId !== session.sessionId) return; // a newer session replaced this one
      if (
        batch.fromStep !== steps.length ||
        batch.nextStep !== steps.length + batch.steps.length
      ) {
        throw new Error("Playback API returned an invalid step window");
      }
      set((s) => ({
        steps: [...s.steps, ...batch.steps],
        done: batch.done,
        fetching: false,
        error: null,
        // The real run length and the data notice arrive with the batches.
        session: s.session && {
          ...s.session,
          totalSteps: batch.totalSteps ?? s.session.totalSteps,
          dataNotice: batch.dataNotice ?? s.session.dataNotice,
        },
      }));
    } catch (e) {
      if (get().session?.sessionId !== session.sessionId) return;
      set({ fetching: false, playing: false, error: messageOf(e) });
    }
  },

  play: () => {
    const { steps, done, cursor } = get();
    if (steps.length === 0) return;
    const atEnd = done && cursor >= steps.length - 1;
    set({ playing: true, ...(atEnd ? { cursor: 0, acc: 0 } : {}) });
  },

  pause: () => set({ playing: false }),

  setSpeed: (stepsPerSecond) => set({ speed: Math.max(0.1, stepsPerSecond) }),

  seek: (index) => {
    const last = Math.max(0, get().steps.length - 1);
    set({ cursor: Math.min(Math.max(0, Math.floor(index)), last), acc: 0 });
  },

  stepOnce: () => {
    const { cursor, steps, done } = get();
    if (cursor < steps.length - 1) set({ cursor: cursor + 1, acc: 0 });
    set({ playing: false });
    if (!done && steps.length - get().cursor < PREFETCH_AHEAD) void get().fetchMore();
  },

  tick: (deltaSeconds) => {
    const s = get();
    if (!s.playing || s.steps.length === 0) return;

    let acc = s.acc + Math.min(deltaSeconds, MAX_FRAME_SECONDS) * s.speed;
    let cursor = s.cursor;
    const last = s.steps.length - 1;
    while (acc >= 1 && cursor < last) {
      acc -= 1;
      cursor += 1;
    }

    let playing = true;
    if (cursor >= last) {
      if (s.done) {
        playing = false; // reached the end
        acc = 0;
      } else {
        acc = Math.min(acc, 1); // hold on the last buffered step until more arrive
      }
    }
    set({ cursor, acc, playing });

    if (!s.done && s.steps.length - cursor < PREFETCH_AHEAD) void get().fetchMore();
  },
}));

/** The step on screen, or undefined before anything has loaded. */
export const selectCurrent = (s: PlaybackState): PlaybackStep | undefined =>
  s.steps[s.cursor];
