// Fixed time zone so the server and the browser print the same text.
const ZONE = "America/Halifax";

export function formatWhen(iso: string): string {
  return new Date(iso).toLocaleString("en-CA", {
    timeZone: ZONE,
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

/** For a simulation timestamp: weekday, date and hour in the house's own time zone. */
export function formatSimTime(iso: string, timeZone: string): string {
  return new Date(iso).toLocaleString("en-CA", {
    timeZone,
    weekday: "short",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}
