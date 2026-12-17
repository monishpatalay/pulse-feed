"use client";

import { AnimatePresence, motion } from "motion/react";
import { tagHue, tagName } from "@/lib/api";
import { AnimatedNumber } from "@/components/ui/AnimatedNumber";
import type { Signal } from "./signals";
import type { FeedState } from "./useFeed";

const EASE = [0.16, 1, 0.3, 1] as const;
const WEIGHT: Record<Signal, number> = { skip: 0, view: 1, "long view": 2, like: 2 };
const TOP_TAGS = 4;

const signalStyle: Record<Signal, string> = {
  skip: "text-muted line-through decoration-rule",
  view: "text-ink-2",
  "long view": "text-ink font-medium",
  like: "text-accent font-medium",
};

export function SignalPanel({ feed }: { feed: FeedState }) {
  const { log, modelVersion } = feed;
  const weights = log.reduce<Record<number, number>>(
    (acc, e) => ({ ...acc, [e.tag]: (acc[e.tag] ?? 0) + WEIGHT[e.signal] }),
    {},
  );
  const total = Object.values(weights).reduce((a, b) => a + b, 0);
  const top = Object.entries(weights)
    .filter(([, w]) => w > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, TOP_TAGS);

  return (
    <motion.aside
      aria-label="Live signals"
      initial={{ opacity: 0, x: 16 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: 0.6, duration: 0.9, ease: EASE }}
      className="ml-auto flex w-full max-w-[320px] flex-col gap-[clamp(1rem,3.5dvh,2rem)]"
    >
      <div className="flex items-end justify-between border-b border-rule pb-4">
        <div>
          <p className="eyebrow flex items-center gap-2">
            <span className="live-dot inline-block size-1.5 rounded-full bg-accent" aria-hidden />
            online model
          </p>
          <p className="serif mt-1 text-[56px] leading-none" aria-live="polite">
            {modelVersion === null ? (
              "—"
            ) : (
              <>
                <span className="text-muted italic">v</span>
                <AnimatedNumber value={modelVersion} />
              </>
            )}
          </p>
        </div>
        <p className="max-w-[17ch] text-right text-[12px] leading-snug text-muted">
          retrained every 10 s from everyone&apos;s swipes
        </p>
      </div>

      <div>
        <h2 className="eyebrow">what you just told it</h2>
        <ol data-testid="event-log" className="relative mt-2">
          {log.length === 0 && (
            <li className="serif py-2 text-[20px] leading-tight text-muted italic">
              Swipe to begin. Linger on what you like.
            </li>
          )}
          {/* popLayout: a fading row leaves the flow at once, so fast toggles can't stack rows
              and push the page. */}
          <AnimatePresence initial={false} mode="popLayout">
            {log.slice(0, 6).map((e) => (
              <motion.li
                key={e.id}
                layout
                initial={{ opacity: 0, y: -12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.45, ease: EASE }}
                className="grid grid-cols-[1fr_auto_3.5rem] items-center gap-3 border-b border-rule/70 py-2 text-[13px]"
              >
                <span className="flex items-center gap-2 font-mono text-[12px]">
                  <span
                    className="size-2 rounded-full"
                    style={{ background: `hsl(${tagHue(e.tag)} 70% 50%)` }}
                    aria-hidden
                  />
                  #{tagName(e.tag)}
                </span>
                <span className={signalStyle[e.signal]}>{e.signal}</span>
                <span className="text-right font-mono text-[11px] text-muted">
                  {e.signal === "like" ? "♥" : `${(e.ms / 1000).toFixed(1)}s`}
                </span>
              </motion.li>
            ))}
          </AnimatePresence>
        </ol>
      </div>

      {top.length > 0 && (
        <div>
          <h2 className="eyebrow">your taste, live</h2>
          <ul className="mt-3 space-y-2.5">
            {top.map(([tag, w]) => (
              <li
                key={tag}
                className="grid grid-cols-[6.5rem_1fr_2.5rem] items-center gap-3 text-[12px]"
              >
                <span className="truncate font-mono" title={`#${tagName(Number(tag))}`}>
                  #{tagName(Number(tag))}
                </span>
                <span className="h-1.5 overflow-hidden rounded-full bg-paper-3">
                  <motion.span
                    className="block h-full origin-left rounded-full"
                    style={{ background: `hsl(${tagHue(Number(tag))} 70% 50%)` }}
                    initial={{ scaleX: 0 }}
                    animate={{ scaleX: w / total }}
                    transition={{ type: "spring", stiffness: 120, damping: 20 }}
                  />
                </span>
                <span className="text-right font-mono text-muted">
                  {Math.round((w / total) * 100)}%
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </motion.aside>
  );
}
