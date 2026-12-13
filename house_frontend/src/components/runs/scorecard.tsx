
// The scorecard metrics the evaluation runner logs, with plain-language names.
const ROWS: { key: string; label: string; format: (v: number) => string }[] = [
  { key: "total_reward", label: "Total reward", format: (v) => v.toFixed(1) },
  { key: "energy_kwh", label: "Energy used", format: (v) => `${v.toFixed(1)} kWh` },
  { key: "energy_cost_cad", label: "Energy cost", format: (v) => `$${v.toFixed(2)}` },
  { key: "discomfort_total_c_hours", label: "Discomfort", format: (v) => `${v.toFixed(1)} °C-hours` },
  { key: "lighting_waste_room_hours", label: "Lights on in empty rooms", format: (v) => `${v.toFixed(1)} room-hours` },
  { key: "hvac_switching_starts", label: "Heating/cooling starts", format: (v) => String(Math.round(v)) },
  { key: "invalid_actions", label: "Invalid actions", format: (v) => String(Math.round(v)) },
];

/** The evaluation team's scorecard for one run, from its logged metrics. */
export default function Scorecard({ metrics }: { metrics: Record<string, number> }) {
  const rows = ROWS.filter((row) => row.key in metrics);
  if (rows.length === 0) return null;
  return (
    <section
      aria-label="Evaluation scorecard"
      className="mb-6 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-4 lg:grid-cols-7"
    >
      {rows.map((row) => (
        <div key={row.key} className="bg-surface px-4 py-3">
          <p className="text-xs text-muted">{row.label}</p>
          <p className="mt-0.5 text-lg font-semibold">{row.format(metrics[row.key])}</p>
        </div>
      ))}
    </section>
  );
}
