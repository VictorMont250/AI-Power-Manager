"use client";

import { selectCurrent, usePlayback } from "@/state/playback";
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

  const { state, decision, validation, outcome } = step;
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

      <Section title={rejected ? "Result (nothing applied, house unchanged)" : "Result"}>
        <p>
          {outcome.totalKwh.toFixed(2)} kWh, ${outcome.costIncrementCad.toFixed(3)} this hour
        </p>
        <p className="text-muted">
          Comfort: living {outcome.comfort.living ?? "n/a (empty)"}, bedroom{" "}
          {outcome.comfort.bedroom ?? "n/a (empty)"}
        </p>
      </Section>
    </div>
  );
}
