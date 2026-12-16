"use client";

import { motion } from "motion/react";

const NODES = [
  "your swipe",
  "POST /events",
  "event bus",
  "Redis state",
  "online trainer",
  "hot swap",
];

/** The pipeline as a strip; pulses travel along it while events are flowing. */
export function Flow({ live }: { live: boolean }) {
  return (
    <div className="relative mt-10 hidden md:block" aria-hidden>
      <div className="absolute top-[7px] right-0 left-0 h-px bg-rule" />
      {live &&
        [0, 1, 2].map((i) => (
          <motion.span
            key={i}
            className="absolute top-[4px] size-[7px] rounded-full bg-accent"
            initial={{ left: "0%", opacity: 0 }}
            animate={{ left: ["0%", "100%"], opacity: [0, 1, 1, 0] }}
            transition={{ duration: 3.2, delay: i * 1.07, repeat: Infinity, ease: "linear" }}
          />
        ))}
      <ol className="relative flex justify-between">
        {NODES.map((n) => (
          <li key={n} className="flex flex-col items-center gap-2">
            <span className="size-[15px] rounded-full border border-ink bg-paper" />
            <span className="font-mono text-[11px] text-muted">{n}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}
