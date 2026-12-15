"use client";

import {
  isEvaluationReplayStep,
  selectCurrent,
  usePlayback,
} from "@/state/playback";
import { CommandSchema } from "@/types/simulation";
import type { Command, RoomId, RoomState } from "@/types/simulation";

const ROOM_NAMES: Record<RoomId, string> = { living: "Living room", bedroom: "Bedroom" };

function describe(command: Command): string {
  const room = ROOM_NAMES[command.room];
  if (command.type === "set_light") return `${room}: light ${command.on ? "on" : "off"}`;
  const target = command.targetC !== undefined ? ` to ${command.targetC} °C` : "";
  return `${room}: heating/cooling ${command.mode}${target}`;
}

function roomLine(room: RoomState): string {
  const parts = [
    `${room.indoorTempC.toFixed(1)} °C`,
    room.occupied ? "occupied" : "empty",
    room.lightOn ? "light on" : "light off",
    `HVAC ${room.hvac.mode}, target ${room.hvac.targetC} °C${room.hvac.running ? " (running)" : ""}`,
  ];
  return parts.join(", ");
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-1">
      <h3 className="text-sm font-medium text-muted">{title}</h3>
      {children}
    </section>
  );
}

/** What happened at the current step: saw, asked for, validation, result. */
export default function TracePanel() {
  const step = usePlayback(selectCurrent);
  if (!step) return <p className="text-sm text-muted">Start a run to see each decision.</p>;

  const { state, decision, validation } = step;
  const evaluation = isEvaluationReplayStep(step);
  const rejected = validation.status === "rejected";

  return (
    <div className="flex flex-col gap-4 text-sm">
      <Section title="The policy saw">
        <p>
          Outdoor {state.simulation.outdoorTempC.toFixed(1)} °C
          {state.electricity && `, ${(state.electricity.pricePerKwh * 100).toFixed(1)}¢/kWh`}
          {", "}
          {state.household.anyoneHome ? "someone home" : "nobody home"}
        </p>
        {(Object.keys(ROOM_NAMES) as RoomId[]).map((id) => (
          <p key={id} className="text-muted">
            <span className="text-ink">{ROOM_NAMES[id]}</span> {roomLine(state.rooms[id])}
          </p>
        ))}
      </Section>

      <Section title={`The policy asked for (${decision.policyVersion})`}>
        {decision.rationale && <p className="italic text-muted">{decision.rationale}</p>}
        {evaluation && (
          <>
            <p className="text-muted">
              Observation: [{step.observation.map((value) => value.toFixed(3)).join(", ")}]
            </p>
            {decision.rawAction && (
              <p className="text-muted">
                Raw action: [{decision.rawAction.map((value) => value.toFixed(3)).join(", ")}]
              </p>
            )}
          </>
        )}
        {decision.commands.length === 0 ? (
          <p>No changes.</p>
        ) : (
          <ul className="list-disc pl-5">
            {decision.commands.map((c, i) => (
              <li key={i}>{describe(c)}</li>
            ))}
          </ul>
        )}
      </Section>

      <Section title="Validation">
        <p className={rejected ? "font-medium text-bad" : "text-ok"}>
          {rejected ? "Rejected: nothing was applied" : "Accepted"}
        </p>
        {(validation.failedCommands ?? []).map((f, i) => {
          const parsed = CommandSchema.safeParse(f.command);
          return (
            <p key={i} className="text-bad">
              {parsed.success ? `${describe(parsed.data)}: ` : ""}
              {f.message}
            </p>
          );
        })}
      </Section>

      {evaluation ? (
        <Section title={rejected ? "Result (nothing applied, house unchanged)" : "Result"}>
          <p>Reward {step.outcome.reward.toFixed(3)}</p>
          <p className="text-muted">
            {step.outcome.energyKwh === null
              ? "Energy n/a"
              : `${step.outcome.energyKwh.toFixed(3)} kWh`}
            {", "}
            {step.outcome.energyCostCad === null
              ? "cost n/a"
              : `$${step.outcome.energyCostCad.toFixed(3)} CAD`}
          </p>
          <p className="break-all text-xs text-muted">
            Reward components: {JSON.stringify(step.outcome.rewardComponents)}
          </p>
        </Section>
      ) : (
        <Section title={rejected ? "Result (nothing applied, house unchanged)" : "Result"}>
          <p>
            {step.outcome.totalKwh.toFixed(2)} kWh, ${step.outcome.costIncrementCad.toFixed(3)} this hour
          </p>
          <p className="text-muted">
            Comfort: living {step.outcome.comfort.living ?? "n/a (empty)"}, bedroom{" "}
            {step.outcome.comfort.bedroom ?? "n/a (empty)"}
          </p>
        </Section>
      )}
    </div>
  );
}
