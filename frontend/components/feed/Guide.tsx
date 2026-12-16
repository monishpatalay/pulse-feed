"use client";

import { motion } from "motion/react";
import type { Control, FeedState } from "./useFeed";

const EASE = [0.16, 1, 0.3, 1] as const;
const HEADLINE = ["A", "feed", "that", "learns", "while", "you", "watch."];

function Key({ k, lit }: { k: string; lit: boolean }) {
  return (
    <motion.kbd
      animate={lit ? { y: [0, 2, 0], backgroundColor: ["#15130f", "#ff5a1f", "#15130f"] } : {}}
      transition={{ duration: 0.45, ease: EASE }}
      className="inline-grid h-6 min-w-6 place-items-center rounded-md bg-ink px-1.5 font-mono text-[11px] text-paper shadow-[0_2px_0_#000]"
    >
      {k}
    </motion.kbd>
  );
}

const STEPS: { n: string; title: string; body: string; keys: string[]; control?: Control }[] = [
  {
    n: "01",
    title: "Watch",
    body: "Stay 5 s and it counts as a long view. Under 1.5 s is a skip.",
    keys: [],
  },
  {
    n: "02",
    title: "Next",
    body: "swipe up or scroll; swipe down (↑ K) goes back",
    keys: ["↓", "J", "Space"],
    control: "next",
  },
  {
    n: "03",
    title: "Like",
    body: "or double-tap; tap ♥ again to unlike",
    keys: ["L"],
    control: "like",
  },
  {
    n: "04",
    title: "Why this?",
    body: "the reason behind each card; tap anywhere to close",
    keys: ["W"],
    control: "why",
  },
];

export function Guide({ pressed }: { pressed: FeedState["pressed"] }) {
  return (
    <section aria-labelledby="guide-title" className="flex max-w-[400px] flex-col justify-center">
      <motion.p
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.2 }}
        className="eyebrow"
      >
        real-time recommender · kuairand-pure
      </motion.p>
      <h1
        id="guide-title"
        className="serif mt-4 text-[clamp(2.6rem,6.2dvh,4.4rem)] leading-[0.92] tracking-tight"
      >
        {HEADLINE.map((w, i) => (
          <span key={i} className="inline-block overflow-hidden pb-[0.08em] align-bottom">
            <motion.span
              className={`inline-block ${w === "learns" ? "text-accent italic" : ""}`}
              initial={{ y: "110%" }}
              animate={{ y: 0 }}
              transition={{ delay: 0.25 + i * 0.06, duration: 0.9, ease: EASE }}
            >
              {w}&nbsp;
            </motion.span>
          </span>
        ))}
      </h1>
      <motion.p
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.8, duration: 0.8, ease: EASE }}
        className="mt-5 max-w-[34ch] text-[15px] leading-relaxed text-ink-2 [@media(max-height:760px)]:hidden"
      >
        Every swipe streams to the server. Your taste updates in milliseconds; the model itself
        retrains every ten seconds.
      </motion.p>

      <ol className="mt-[clamp(1.25rem,4dvh,2.5rem)] border-t border-rule">
        {STEPS.map((s, i) => {
          const lit = !!s.control && pressed?.control === s.control;
          return (
            <motion.li
              key={s.n}
              initial={{ opacity: 0, x: -12 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.9 + i * 0.08, duration: 0.6, ease: EASE }}
              className="grid grid-cols-[2.25rem_1fr_auto] items-baseline gap-x-3 border-b border-rule py-[clamp(0.55rem,1.6dvh,0.9rem)]"
            >
              <span className="font-mono text-[11px] text-muted">{s.n}</span>
              <span>
                <span className="serif text-[22px] leading-none">{s.title}</span>
                <span className="mt-0.5 block text-[12.5px] text-muted">{s.body}</span>
              </span>
              <span className="flex gap-1" key={lit ? pressed?.at : "idle"}>
                {s.keys.map((k) => (
                  <Key key={k} k={k} lit={lit} />
                ))}
              </span>
            </motion.li>
          );
        })}
      </ol>
    </section>
  );
}
