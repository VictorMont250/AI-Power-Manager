import type { ReactNode } from "react";

type Props = {
  title?: string;
  aside?: ReactNode; // controls on the right of the title
  padded?: boolean; // false when the content should touch the panel edges
  className?: string;
  children: ReactNode;
};

/** The one container used for every block of content. */
export default function Panel({ title, aside, padded = true, className = "", children }: Props) {
  return (
    <section className={`rounded-xl border border-line bg-surface ${className}`}>
      {(title || aside) && (
        <header className="flex items-center justify-between gap-3 border-b border-line px-5 py-3">
          {title && <h2 className="text-sm font-semibold">{title}</h2>}
          {aside}
        </header>
      )}
      <div className={padded ? "p-5" : ""}>{children}</div>
    </section>
  );
}
