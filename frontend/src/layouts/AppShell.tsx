import { useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { Menu, Moon, Sun, X } from "lucide-react";
import { useTheme } from "@/hooks/useTheme";
import { useModelsStatus } from "@/hooks/queries";
import { Tip } from "@/components/ui/tooltip";
import { stateText } from "@/components/EngineState";
import { cn } from "@/lib/utils";
import type { EngineStatus } from "@/types/api";

const NAV = [
  { to: "/dashboard", label: "Dashboard" },
  { to: "/text", label: "Text" },
  { to: "/image", label: "Image" },
  { to: "/video", label: "Video" },
  { to: "/cross-modal", label: "Cross-Modal" },
  { to: "/combined", label: "Combined" },
  { to: "/history", label: "History" },
  { to: "/models", label: "Models" },
];

function Mark() {
  return (
    <svg viewBox="0 0 32 32" className="size-7" aria-hidden>
      <rect width="32" height="32" rx="7" className="fill-ink" />
      <path d="M7 21h18M7 21v-3M12 21v-6M17 21v-9M22 21v-4" className="stroke-paper" strokeWidth="2.2" strokeLinecap="round" />
      <circle cx="17" cy="9" r="2.4" className="fill-paper" />
    </svg>
  );
}

function dot(s?: EngineStatus) {
  if (!s) return "bg-rule-strong";
  if (s.state === "ready" || s.state === "not_loaded") return "bg-good";
  if (s.state === "loading") return "bg-ink-3 animate-pulse";
  if (s.state === "error" || s.state === "dependency_missing") return "bg-bad";
  return "bg-warn";
}

function EngineDots() {
  const { data } = useModelsStatus();
  const items: [string, EngineStatus | undefined][] = [
    ["Text", data?.text],
    ["Image", data?.image],
    ["Video", data?.video],
  ];
  return (
    <Link to="/models" className="flex items-center gap-2 rounded-md px-2 py-1.5 hover:bg-surface-2" aria-label="Model status">
      {items.map(([name, s]) => (
        <Tip key={name} content={`${name}: ${stateText(s)}`} side="bottom">
          <span className="flex items-center gap-1 text-xs text-ink-2">
            <span className={cn("size-2 rounded-full", dot(s))} />
            <span className="hidden xl:inline">{name}</span>
          </span>
        </Tip>
      ))}
    </Link>
  );
}

export function AppShell() {
  const { theme, toggle } = useTheme();
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  const linkCls = ({ isActive }: { isActive: boolean }) =>
    cn(
      "rounded-md px-3 py-1.5 text-[15px] transition-colors",
      isActive ? "bg-ink text-paper" : "text-ink-2 hover:bg-surface-2 hover:text-ink",
    );

  return (
    <div className="flex min-h-dvh flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:z-50 focus:rounded focus:bg-ink focus:px-3 focus:py-2 focus:text-paper">
        Skip to content
      </a>
      <header className="sticky top-0 z-30 border-b border-rule bg-paper/92 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-7xl items-center gap-4 px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5" aria-label="Home">
            <Mark />
            <span className="leading-tight">
              <span className="block text-[15px] font-semibold tracking-[-0.01em]">Fake Content Verification</span>
              <span className="block text-xs text-ink-3">Text, image and video</span>
            </span>
          </Link>
          <nav className="ml-4 hidden items-center gap-1 lg:flex" aria-label="Main">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} className={linkCls}>
                {n.label}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-1">
            <EngineDots />
            <button
              type="button"
              onClick={toggle}
              className="grid size-9 cursor-pointer place-items-center rounded-md text-ink-2 hover:bg-surface-2 hover:text-ink"
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            >
              {theme === "dark" ? <Sun className="size-[18px]" /> : <Moon className="size-[18px]" />}
            </button>
            <button
              type="button"
              className="grid size-9 cursor-pointer place-items-center rounded-md hover:bg-surface-2 lg:hidden"
              aria-label="Open menu"
              aria-expanded={open}
              onClick={() => setOpen((o) => !o)}
            >
              {open ? <X className="size-5" /> : <Menu className="size-5" />}
            </button>
          </div>
        </div>
        {open && (
          <nav className="border-t border-rule px-4 py-3 lg:hidden" aria-label="Mobile">
            <div className="grid grid-cols-2 gap-1 sm:grid-cols-4">
              {NAV.map((n) => (
                <NavLink key={n.to} to={n.to} className={linkCls} onClick={() => setOpen(false)}>
                  {n.label}
                </NavLink>
              ))}
            </div>
          </nav>
        )}
      </header>
      <main id="main" key={loc.pathname} className="flex-1">
        <Outlet />
      </main>
      <footer className="border-t border-rule">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 py-6 text-sm text-ink-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <p>Multi-Modal Fake Content Detection and Verification System. Final-year engineering project.</p>
          <p>Results are model assessments, not proof. Always read the evidence and limitations.</p>
        </div>
      </footer>
    </div>
  );
}

export function PageHeader({ title, intro, children }: { title: string; intro?: string; children?: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-7xl px-4 pt-10 sm:px-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-6">
        <div className="max-w-3xl">
          <h1 className="text-[2rem] font-semibold leading-tight tracking-[-0.02em] sm:text-[2.5rem]">{title}</h1>
          {intro && <p className="mt-2 text-[17px] text-ink-2">{intro}</p>}
        </div>
        {children}
      </div>
    </div>
  );
}

export function Page({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("mx-auto max-w-7xl px-4 py-8 sm:px-6", className)}>{children}</div>;
}
