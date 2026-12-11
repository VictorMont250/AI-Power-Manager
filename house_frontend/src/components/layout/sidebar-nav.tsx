"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense, type ReactNode } from "react";

const icon = (d: string): ReactNode => (
  <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={d} />
  </svg>
);

const ITEMS = [
  { href: "/", label: "Dashboard", icon: icon("M4 5h7v7H4zM13 5h7v4h-7zM13 11h7v8h-7zM4 14h7v5H4z") },
  { href: "/runs", label: "Runs", icon: icon("M5 4l14 8-14 8z") },
  { href: "/policies", label: "Policies", icon: icon("M12 3l8 3v5c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6z") },
  { href: "/demo", label: "Live demo", icon: icon("M3 11l9-7 9 7M5 10v9h14v-9") },
];

type Props = { horizontal?: boolean };

/** The links. `pathname` is null while the page address is not known yet, so nothing is highlighted. */
function NavList({ pathname, horizontal }: { pathname: string | null; horizontal: boolean }) {
  const isActive = (href: string) =>
    pathname !== null && (href === "/" ? pathname === "/" : pathname.startsWith(href));

  return (
    <nav aria-label="Main">
      <ul className={horizontal ? "flex gap-1 overflow-x-auto" : "flex flex-col gap-1"}>
        {ITEMS.map((item) => (
          <li key={item.href}>
            <Link
              href={item.href}
              aria-current={isActive(item.href) ? "page" : undefined}
              className={`flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors ${
                isActive(item.href)
                  ? "bg-raised font-medium text-accent"
                  : "text-muted hover:bg-raised hover:text-ink"
              }`}
            >
              {item.icon}
              <span className="whitespace-nowrap">{item.label}</span>
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}

// usePathname reads the page address, which Next.js only knows at request time.
// Next requires that read to sit inside a Suspense boundary.
function ActiveNav({ horizontal }: Props) {
  return <NavList pathname={usePathname()} horizontal={horizontal ?? false} />;
}

export default function SidebarNav({ horizontal = false }: Props) {
  return (
    <Suspense fallback={<NavList pathname={null} horizontal={horizontal} />}>
      <ActiveNav horizontal={horizontal} />
    </Suspense>
  );
}