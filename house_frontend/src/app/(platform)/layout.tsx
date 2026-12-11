import type { ReactNode } from "react";
import BackendStatus from "@/components/layout/backend-status";
import SidebarNav from "@/components/layout/sidebar-nav";

function Brand() {
  return (
    <div className="flex items-center gap-3">
      <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent/15 text-accent">
        <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M3 11l9-7 9 7M5 10v9h14v-9M10 19v-5h4v5" />
        </svg>
      </span>
      <div className="leading-tight">
        <p className="font-semibold">Smart House</p>
        <p className="text-xs text-muted">AI energy management</p>
      </div>
    </div>
  );
}

export default function PlatformLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col justify-between border-r border-line bg-surface p-4 md:flex">
        <div className="flex flex-col gap-8">
          <Brand />
          <SidebarNav />
        </div>
        <BackendStatus />
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-col gap-3 border-b border-line bg-surface p-4 md:hidden">
          <Brand />
          <SidebarNav horizontal />
        </header>
        <div className="flex-1 p-4 sm:p-6 lg:p-8">{children}</div>
      </div>
    </div>
  );
}
