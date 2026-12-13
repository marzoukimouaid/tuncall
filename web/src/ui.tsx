import { useEffect, useState } from "react";
import type { Status } from "./api";

export const POLL_MS = 3000; // D-50b: the dashboard polls; no WebSockets

export const time = (s: number) =>
  `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// D-60i: speaker 1 periwinkle, speaker 2 saffron, any further speaker in stone.
const SPEAKER_COLOR = ["var(--s1)", "var(--s2)", "var(--stone)"];
const SPEAKER_WASH = ["var(--s1-wash)", "var(--s2-wash)", "var(--sunk)"];
export const speakerColor = (i: number) => SPEAKER_COLOR[Math.min(i, 2)];
export const speakerWash = (i: number) => SPEAKER_WASH[Math.min(i, 2)];

const ROLE_RANK = { agent: 0, customer: 1, unknown: 2 };
/** A call's speakers, agent first and customer second, so index colours mean role everywhere:
 * agent periwinkle, customer saffron (owner's rule, 2026-12-13). Others keep their first-turn order. */
export function speakerOrder(turns: { speaker: string; role: keyof typeof ROLE_RANK }[]): string[] {
  const role = new Map<string, keyof typeof ROLE_RANK>();
  for (const t of turns) if (!role.has(t.speaker)) role.set(t.speaker, t.role);
  return [...role.keys()].sort((a, b) => ROLE_RANK[role.get(a)!] - ROLE_RANK[role.get(b)!]);
}

const STATUS_DOT: Record<Status, string> = {
  queued: "bg-stone",
  processing: "bg-warn animate-pulse",
  done: "bg-good",
  failed: "bg-bad",
};

export const OUTCOME_DOT: Record<"resolved" | "unresolved" | "escalated", string> = {
  resolved: "bg-good",
  unresolved: "bg-bad",
  escalated: "bg-warn",
};

export function StatusBadge({ status }: { status: Status }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-rule-strong px-2.5 py-1 font-mono text-[11px] leading-none tracking-wider text-ink uppercase">
      <i className={`size-1.5 rounded-full ${STATUS_DOT[status]}`} />
      {status}
    </span>
  );
}

export function Chip({ label, className = "" }: { label: string; className?: string }) {
  return (
    <span
      dir="auto"
      className={`rounded border border-rule px-1.5 py-0.5 font-mono text-[11px] text-ink-soft ${className}`}
    >
      {label}
    </span>
  );
}

/** TunCall's mark: level bars (speaker 1, speaker 2) ending in the owner's flat tail (D-60i). */
export function Mark({ className = "size-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 100 100" className={className} aria-hidden fill="none" strokeWidth={9}>
      <g strokeLinecap="round">
        <path d="M14 50 V50" stroke="var(--ink)" />
        <path d="M30 30 V70" stroke="var(--s1)" />
        <path d="M46 18 V82" stroke="var(--s2)" />
        <path d="M62 40 V60" stroke="var(--ink)" />
        <path d="M78 50 H90" stroke="var(--ink)" />
      </g>
    </svg>
  );
}

/** `compact`: the name hides on phones, so a header fits one row. */
export function Wordmark({ compact = false }: { compact?: boolean }) {
  return (
    <span className="flex items-center gap-2.5 text-[17px] font-semibold tracking-tight text-ink">
      <Mark />
      <span className={compact ? "hidden sm:inline" : undefined}>TunCall</span>
    </span>
  );
}

/** The owner's personal mark (portfolio brand), used only in the "by" credit. */
export function PersonalMark({ className = "size-[18px]" }: { className?: string }) {
  return (
    <svg viewBox="0 0 100 100" className={className} aria-hidden fill="none" strokeWidth={9}>
      <g strokeLinecap="round" strokeLinejoin="round">
        <path d="M8 72 C12 72 14 30 22 30 C30 30 32 72 36 72" stroke="var(--ink)" />
        <path d="M36 72 C40 72 42 30 50 30 C58 30 60 72 64 72" stroke="var(--s1)" />
        <path d="M64 72 H92" stroke="var(--ink)" />
      </g>
    </svg>
  );
}

type Theme = "" | "dark" | "light";
const THEMES: [Theme, string][] = [
  ["", "Auto"],
  ["dark", "Dark"],
  ["light", "Light"],
];

function applyTheme(t: Theme) {
  if (t) document.documentElement.dataset.theme = t;
  else delete document.documentElement.dataset.theme;
}

/** Auto / dark / light switch; the choice is remembered per browser. */
export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      return (localStorage.getItem("theme") as Theme) ?? "";
    } catch {
      return "";
    }
  });
  useEffect(() => {
    applyTheme(theme);
    try {
      localStorage.setItem("theme", theme);
    } catch {
      /* storage blocked: the choice lasts for this page only */
    }
  }, [theme]);
  const i = Math.max(0, THEMES.findIndex(([t]) => t === theme)); // unknown stored value: Auto
  return (
    <>
      {/* phones: one button that cycles, so headers stay one row */}
      <button
        type="button"
        onClick={() => setTheme(THEMES[(i + 1) % THEMES.length][0])}
        aria-label={`Theme: ${THEMES[i][1]}. Change theme`}
        className="rounded-lg border border-rule-strong px-2 py-1 font-mono text-[11px] text-ink-soft hover:text-ink sm:hidden"
      >
        {THEMES[i][1]}
      </button>
    <div role="group" aria-label="Theme" className="hidden rounded-lg border border-rule-strong p-0.5 sm:inline-flex">
      {THEMES.map(([t, name]) => (
        <button
          key={name}
          type="button"
          aria-pressed={theme === t}
          onClick={() => setTheme(t)}
          className={`rounded-md px-2 py-1 font-mono text-[11px] ${
            theme === t ? "bg-ink text-bg" : "text-ink-soft hover:text-ink"
          }`}
        >
          {name}
        </button>
      ))}
    </div>
    </>
  );
}

export function PageTitle({
  label,
  title,
  children,
}: {
  label: string;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div>
        <span className="label">{label}</span>
        <h1 className="mt-1 text-[28px] font-medium tracking-[-0.02em]">{title}</h1>
      </div>
      {children}
    </div>
  );
}

export function PlayButton({ playing, onClick }: { playing: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={playing ? "Pause" : "Play"}
      className="grid size-10 shrink-0 place-items-center rounded-full border border-rule bg-raised text-ink"
    >
      <svg viewBox="0 0 14 14" className="size-3.5 fill-current" aria-hidden>
        {playing ? (
          <>
            <rect x="2" y="1" width="3.5" height="12" rx="1" />
            <rect x="8.5" y="1" width="3.5" height="12" rx="1" />
          </>
        ) : (
          <path d="M3 1.5v11l9.5-5.5z" />
        )}
      </svg>
    </button>
  );
}
