"use client";

import { Component, Suspense, type ReactNode } from "react";

type Props = { fallback?: ReactNode; children: ReactNode };

/**
 * A missing or broken model file must never take the whole scene down.
 * If anything inside fails to load, this shows the fallback (nothing, by default).
 */
class Boundary extends Component<Props, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: unknown) {
    console.warn("A 3D model could not be loaded:", error);
  }

  render() {
    return this.state.failed ? (this.props.fallback ?? null) : this.props.children;
  }
}

/** Wrap anything that loads model files: handles both "still loading" and "failed to load". */
export function Safe({ fallback, children }: Props) {
  return (
    <Boundary fallback={fallback}>
      <Suspense fallback={fallback ?? null}>{children}</Suspense>
    </Boundary>
  );
}
