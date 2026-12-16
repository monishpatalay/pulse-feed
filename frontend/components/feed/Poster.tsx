"use client";

import { motion } from "motion/react";
import type { Card } from "@/lib/api";
import { tagHue } from "@/lib/api";

const fmt = new Intl.NumberFormat("en", { notation: "compact" });
const LONG_VIEW_MS = 5000;
const LONG_VIEW_FRACTION = 0.7;

/**
 * KuaiRand ships no media, so the "video" is a living poster made from the item's real metadata:
 * hue from its tag, the play bar runs for its real duration, the tick marks the long-view line.
 */
export function Poster({ item, fresh }: { item: Card; fresh: boolean }) {
  const { card } = item;
  const hue = tagHue(card.primary_tag);
  const longAt = Math.min(LONG_VIEW_MS, LONG_VIEW_FRACTION * card.duration_s * 1000);
  const longFrac = Math.min(1, longAt / (card.duration_s * 1000));
  return (
    <div className="absolute inset-0 overflow-hidden" style={{ background: `hsl(${hue} 45% 14%)` }}>
      <div
        aria-hidden
        className="drift absolute -inset-1/4"
        style={{
          background: `radial-gradient(40% 35% at 30% 30%, hsl(${hue} 90% 62%) 0%, transparent 70%),
            radial-gradient(45% 40% at 75% 65%, hsl(${(hue + 50) % 360} 85% 52%) 0%, transparent 70%),
            radial-gradient(35% 30% at 40% 85%, hsl(${(hue + 320) % 360} 80% 40%) 0%, transparent 70%)`,
          filter: "blur(24px)",
        }}
      />
      <div
        aria-hidden
        className="absolute inset-0 bg-gradient-to-b from-black/30 via-transparent to-black/70"
      />

      <motion.p
        initial={{ opacity: 0, y: 24, filter: "blur(8px)" }}
        animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
        transition={{ delay: 0.15, duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
        className="serif absolute top-[30%] left-[7%] text-[clamp(5rem,30cqw,9rem)] leading-[0.8] text-white/90 italic"
      >
        #{card.primary_tag}
      </motion.p>

      {fresh && (
        <motion.span
          initial={{ opacity: 0, y: -6 }}
          animate={{ opacity: 1, y: 0 }}
          className="absolute top-[12%] left-1/2 -translate-x-1/2 rounded-full bg-white/15 px-3 py-1 text-[11px] whitespace-nowrap text-white backdrop-blur-md"
        >
          ↻ re-ranked from your last swipe
        </motion.span>
      )}

      <div className="absolute right-[22%] bottom-[7%] left-[6%] text-white">
        <p className="text-[13px] font-semibold">
          @kuairand <span className="font-normal text-white/60">· video {item.video_id}</span>
        </p>
        <p className="mt-1 flex flex-wrap gap-x-2 text-[13px] text-white/85">
          {card.tags.map((t) => (
            <span key={t}>#{t}</span>
          ))}
        </p>
        <p className="mt-1.5 font-mono text-[11px] text-white/60">
          {card.duration_s.toFixed(0)}s · {fmt.format(card.views)} views ·{" "}
          {(card.ctr * 100).toFixed(0)}% click
        </p>
      </div>

      <div className="absolute right-[5%] bottom-[3.2%] left-[5%] h-[3px] rounded-full bg-white/20">
        <motion.div
          className="h-full origin-left rounded-full bg-white"
          initial={{ scaleX: 0 }}
          animate={{ scaleX: 1 }}
          transition={{ duration: card.duration_s, ease: "linear", repeat: Infinity }}
        />
        <span
          title="long view"
          className="absolute -top-[3px] h-[9px] w-[2px] rounded bg-accent"
          style={{ left: `${longFrac * 100}%` }}
        />
      </div>
    </div>
  );
}
