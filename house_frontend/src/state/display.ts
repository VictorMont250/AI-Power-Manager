import type { PlaybackState } from "@/state/playback";
import type { HouseState } from "@/types/simulation";

/**
 * The house state to draw: the result of the current step. A rejected step
 * applies nothing, so its nextState is simply the unchanged state.
 */
export const selectDisplayState = (s: PlaybackState): HouseState | undefined =>
  s.steps[Math.min(s.cursor, s.steps.length - 1)]?.nextState ?? s.steps[0]?.state;
