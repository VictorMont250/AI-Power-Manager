import { ROOM_IDS } from "@/types/simulation";
import type {
  Command,
  HouseState,
  HvacMode,
  RoomId,
  StepResult,
} from "@/types/simulation";

/**
 * FIXTURE ONLY. Fake, repeatable data so the UI can be built before the real
 * backend exists. This is NOT a simulator: real states come from the backend.
 * The same seed and scenario always give the same run.
 */

export const MOCK_SCENARIOS = ["winter-week", "away-week"] as const;
export type MockScenario = (typeof MOCK_SCENARIOS)[number];
export const MOCK_TOTAL_STEPS = 168; // seven days, one step per hour

export function isMockScenario(value: string): value is MockScenario {
  return (MOCK_SCENARIOS as readonly string[]).includes(value);
}

/* ---------- session ids carry the seed and scenario, so no server state ---------- */

export function mockSessionId(seed: number, scenario: MockScenario): string {
  return `mock_${scenario}_${seed}`;
}

export function parseMockSessionId(
  id: string,
): { seed: number; scenario: MockScenario } | null {
  const match = /^mock_([a-z]+(?:-[a-z]+)*)_(-?\d+)$/.exec(id);
  if (!match || !isMockScenario(match[1])) return null;
  return { scenario: match[1], seed: Number(match[2]) };
}

/* ---------- time ---------- */

const TIME_ZONE = "America/Halifax";
const UTC_OFFSET_HOURS = -4; // Halifax winter time; this fixture has no daylight saving
// Monday 2026-01-12 at 00:00 local time
const START_UTC_MS = Date.UTC(2026, 0, 12, -UTC_OFFSET_HOURS);

function isoLocal(step: number): string {
  const ms = START_UTC_MS + (step + UTC_OFFSET_HOURS) * 3_600_000;
  return new Date(ms).toISOString().slice(0, 19) + "-04:00";
}

/* ---------- small helpers ---------- */

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const round1 = (n: number) => Math.round(n * 10) / 10;
const round2 = (n: number) => Math.round(n * 100) / 100;
const round4 = (n: number) => Math.round(n * 10000) / 10000;

type Setting = { lightOn: boolean; mode: HvacMode; targetC: number };
type Settings = Record<RoomId, Setting>;
type Temps = Record<RoomId, number>;

function occupancyAt(step: number, scenario: MockScenario) {
  if (scenario === "away-week") {
    return { living: false, bedroom: false, anyoneHome: false };
  }
  const hour = step % 24;
  const weekend = Math.floor(step / 24) >= 5;
  const bedroom = hour >= 23 || hour < 7;
  const living = weekend
    ? hour >= 7 && hour < 23
    : (hour >= 7 && hour < 9) || (hour >= 17 && hour < 23);
  const away = !weekend && hour >= 9 && hour < 17;
  return { living, bedroom, anyoneHome: !away };
}

function priceAt(step: number): number {
  const hour = step % 24;
  const weekday = Math.floor(step / 24) < 5;
  const peak = weekday && ((hour >= 7 && hour < 11) || (hour >= 17 && hour < 21));
  return peak ? 0.37 : 0.19; // CAD per kWh
}

function isRunning(temp: number, mode: HvacMode, target: number): boolean {
  if (mode === "off") return false;
  if (mode === "heat") return temp < target - 0.5;
  if (mode === "cool") return temp > target + 0.5;
  return Math.abs(temp - target) > 0.5; // auto
}

function comfortScore(temp: number): number {
  const distance = temp < 20 ? 20 - temp : temp > 23 ? temp - 23 : 0;
  return Math.max(0, round1(100 - 25 * distance));
}

function buildState(
  step: number,
  settings: Settings,
  temps: Temps,
  outdoorTempC: number,
  scenario: MockScenario,
): HouseState {
  const occ = occupancyAt(step, scenario);
  const room = (id: RoomId) => ({
    occupied: occ[id],
    indoorTempC: temps[id],
    lightOn: settings[id].lightOn,
    hvac: {
      mode: settings[id].mode,
      targetC: settings[id].targetC,
      running: isRunning(temps[id], settings[id].mode, settings[id].targetC),
    },
  });
  return {
    schemaVersion: "house-state-v1",
    simulation: {
      step,
      timestamp: isoLocal(step),
      timeZone: TIME_ZONE,
      timeStepMinutes: 60,
      outdoorTempC,
    },
    electricity: { pricePerKwh: priceAt(step), currency: "CAD" },
    household: { anyoneHome: occ.anyoneHome },
    rooms: { living: room("living"), bedroom: room("bedroom") },
  };
}

/* ---------- a stand-in policy, validator and "next state" ---------- */

function decide(obs: HouseState): { requested: Settings; commands: Command[] } {
  const hour = obs.simulation.step % 24;
  const requested = {} as Settings;
  const commands: Command[] = [];
  for (const room of ROOM_IDS) {
    const current = obs.rooms[room];
    const targetC = current.occupied ? 21 : obs.household.anyoneHome ? 18 : 16;
    const lightOn = current.occupied && (hour < 7 || hour >= 17);
    requested[room] = { lightOn, mode: "auto", targetC };
    if (lightOn !== current.lightOn) {
      commands.push({ type: "set_light", room, on: lightOn });
    }
    if (current.hvac.mode !== "auto" || current.hvac.targetC !== targetC) {
      commands.push({ type: "set_hvac", room, mode: "auto", targetC });
    }
  }
  return { requested, commands };
}

function validate(commands: Command[]) {
  const errors: { index: number; message: string }[] = [];
  commands.forEach((command, index) => {
    if (
      command.type === "set_hvac" &&
      "targetC" in command &&
      (
        command.targetC < 16 ||
        command.targetC > 28 ||
        !Number.isInteger(command.targetC * 2)
      )
    ) {
      errors.push({
        index,
        message: `targetC ${command.targetC} must be 16-28 in 0.5 °C increments`,
      });
    }
  });
  return { errors };
}

function applyCommands(settings: Settings, commands: Command[]): Settings {
  const next: Settings = {
    living: { ...settings.living },
    bedroom: { ...settings.bedroom },
  };
  for (const command of commands) {
    if (command.type === "set_light") {
      next[command.room].lightOn = command.on;
    } else {
      next[command.room].mode = command.mode;
      if ("targetC" in command) next[command.room].targetC = command.targetC;
    }
  }
  return next;
}

/* ---------- the fixture run ---------- */

const BAD_COMMAND_STEP = 6; // shows a rejected decision in the trace

function generateRun(seed: number, scenario: MockScenario): StepResult[] {
  const rng = mulberry32(seed);
  const noise = Array.from({ length: MOCK_TOTAL_STEPS + 1 }, () => (rng() - 0.5) * 2);
  const outdoorAt = (step: number) => {
    const base = scenario === "away-week" ? -8 : -5;
    const swing = 4 * Math.sin(((step % 24) - 9) / 24 * 2 * Math.PI);
    return round1(base + swing + noise[step]);
  };

  let settings: Settings = {
    living: { lightOn: false, mode: "auto", targetC: 21 },
    bedroom: { lightOn: false, mode: "auto", targetC: 19 },
  };
  let temps: Temps = {
    living: round2(18 + rng() * 2),
    bedroom: round2(18 + rng() * 2),
  };
  let current = buildState(0, settings, temps, outdoorAt(0), scenario);
  const results: StepResult[] = [];

  for (let step = 0; step < MOCK_TOTAL_STEPS; step++) {
    const observation = current;

    const decision = decide(observation);
    let commands = decision.commands;
    let requested = decision.requested;
    if (step === BAD_COMMAND_STEP) {
      requested = { ...requested, bedroom: { ...requested.bedroom, targetC: 35 } };
      commands = commands.filter(
        (c) => !(c.type === "set_hvac" && c.room === "bedroom"),
      );
      commands.push({ type: "set_hvac", room: "bedroom", mode: "auto", targetC: 35 });
    }

    // Like the real backend: one bad command rejects the whole decision.
    const { errors } = validate(commands);
    const rejected = errors.length > 0;
    const newSettings = rejected ? settings : applyCommands(settings, commands);

    // Fake the next hour. Not physics, just plausible-looking numbers.
    const outdoorNow = outdoorAt(step);
    const nextTemps = {} as Temps;
    let lighting = 0;
    let heating = 0;
    let cooling = 0;
    for (const room of ROOM_IDS) {
      const t = temps[room];
      const s = newSettings[room];
      const running = isRunning(t, s.mode, s.targetC);
      let next = t + (outdoorNow - t) * 0.04;
      if (running) next += (s.targetC - next) * 0.25;
      nextTemps[room] = round2(next);
      if (s.lightOn) lighting += room === "living" ? 0.06 : 0.03;
      if (running && s.targetC > t) heating += 1.2;
      if (running && s.targetC < t) cooling += 0.9;
    }
    const nextState = buildState(
      step + 1,
      newSettings,
      nextTemps,
      outdoorAt(step + 1),
      scenario,
    );
    const price = priceAt(step);

    const requestedState = {
      living: {
        lightOn: requested.living.lightOn,
        hvacMode: requested.living.mode,
        targetC: requested.living.targetC,
      },
      bedroom: {
        lightOn: requested.bedroom.lightOn,
        hvacMode: requested.bedroom.mode,
        targetC: requested.bedroom.targetC,
      },
    };

    results.push({
      step,
      state: observation,
      decision: {
        schemaVersion: "policy-decision-v1",
        policyVersion: "rule-baseline-mvp-001",
        observationSchemaVersion: "house-state-v1",
        deterministic: true,
        rationale: ROOM_IDS.map((room) =>
          observation.rooms[room].occupied
            ? `${room} occupied: hold ${requested[room].targetC} C`
            : `${room} empty: ${requested[room].targetC} C`,
        ).join("; "),
        requestedState,
        commands,
      },
      validation: {
        status: rejected ? "rejected" : "ok",
        errors,
        ...(rejected && {
          failedCommands: errors.map((e) => ({
            index: e.index,
            command: commands[e.index],
            message: e.message,
          })),
        }),
      },
      // Like the real backend: a rejected step applies nothing, so nextState
      // is the unchanged state and the outcome is still reported.
      nextState: rejected ? observation : nextState,
      outcome: {
        energy: {
          lightingKwh: round4(lighting),
          heatingKwh: round4(heating),
          coolingKwh: round4(cooling),
        },
        totalKwh: round4(lighting + heating + cooling),
        costIncrementCad: round4((lighting + heating + cooling) * price),
        comfort: {
          living: observation.rooms.living.occupied ? comfortScore(nextTemps.living) : null,
          bedroom: observation.rooms.bedroom.occupied ? comfortScore(nextTemps.bedroom) : null,
        },
      },
    });

    settings = newSettings;
    temps = nextTemps;
    current = nextState;
  }
  return results;
}

const cache = new Map<string, StepResult[]>();

export function getMockRun(seed: number, scenario: MockScenario): StepResult[] {
  const key = `${scenario}:${seed}`;
  let run = cache.get(key);
  if (!run) {
    run = generateRun(seed, scenario);
    cache.set(key, run);
  }
  return run;
}
