import type { PlaybackState } from "@/state/playback";
import type { HouseState } from "@/types/simulation";

/**
 * The house state to draw. A rejected step has no nextState, so we walk back
 * to the last step that did and keep showing that one.
 */
export const selectDisplayState = (s: PlaybackState): HouseState | undefined => {
  for (let i = Math.min(s.cursor, s.steps.length - 1); i >= 0; i--) {
    const next = s.steps[i]?.nextState;
    if (next) return next;
  }
  return s.steps[0]?.state;
};
