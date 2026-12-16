"use client";

import { motion } from "motion/react";
import type { Card } from "@/lib/api";
import { photoFor, tagHue, tagName } from "@/lib/api";
import { useState } from "react";

const fmt = new Intl.NumberFormat("en", { notation: "compact" });
const LONG_VIEW_MS = 5000;
const LONG_VIEW_FRACTION = 0.7;

/**
 * KuaiRand ships no media, so each tag gets a stand-in topic and the card shows a CC photo of it
 * (Openverse, picked by video id so it is stable). Same tag, same kind of photo: when the model
 * learns you like a tag, you see it. The play bar runs for the real duration; the tick marks the
 * long-view line. The tag hue shows while the photo loads, or if it fails.
 */
export function Poster({ item, fresh }: { item: Card; fresh: boolean }) {
  const { card } = item;
  const hue = tagHue(card.primary_tag);
  const longAt = Math.min(LONG_VIEW_MS, LONG_VIEW_FRACTION * card.duration_s * 1000);
  const longFrac = Math.min(1, longAt / (card.duration_s * 1000));
  const photo = photoFor(item.video_id, card.primary_tag);
  const [failed, setFailed] = useState(false);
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
      {/* ponytail: plain <img>, no next/image; Openverse thumbnails are already resized. */}
      {photo && !failed && (
        <motion.img
          src={photo.src}
          alt={tagName(card.primary_tag)}
          draggable={false}
          onError={() => setFailed(true)}
          initial={{ opacity: 0, scale: 1.08 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
          className="absolute inset-0 h-full w-full object-cover"
        />
      )}
      <div
        aria-hidden
        className="absolute inset-0 bg-gradient-to-b from-black/40 via-transparent to-black/80"
      />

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
        {/* In the caption's flow, so a long tag or caption pushes it up instead of overlapping. */}
        <motion.p
          initial={{ opacity: 0, y: 24, filter: "blur(8px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          transition={{ delay: 0.15, duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
          className="serif mb-3 text-[clamp(3rem,18cqw,5.5rem)] leading-[0.9] break-words text-white italic drop-shadow-lg"
        >
          #{tagName(card.primary_tag)}
        </motion.p>
        <p className="text-[13px] font-semibold">
          @kuairand <span className="font-normal text-white/60">· video {item.video_id}</span>
        </p>
        <p className="mt-1 flex flex-wrap gap-x-2 text-[13px] text-white/85">
          {card.tags.map((t) => (
            <span key={t}>#{tagName(t)}</span>
          ))}
        </p>
        <p className="mt-1.5 font-mono text-[11px] text-white/60">
          {card.duration_s.toFixed(0)}s · {fmt.format(card.views)} views ·{" "}
          {(card.ctr * 100).toFixed(0)}% click
        </p>
        {photo && !failed && (
          <a
            href={photo.page}
            target="_blank"
            rel="noopener noreferrer"
            className="mt-1 block truncate text-[10px] text-white/45 hover:text-white/80"
          >
            stand-in photo · {photo.by} · {photo.license}
          </a>
        )}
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
