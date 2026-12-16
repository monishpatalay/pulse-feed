"use client";

import { AnimatePresence, motion } from "motion/react";
import { useRef } from "react";
import { nameTags, tagName } from "@/lib/api";
import { ChevronDown, Heart, Spark } from "./icons";
import { Poster } from "./Poster";
import type { FeedState } from "./useFeed";

const SWIPE_PX = 70;
const SWIPE_VELOCITY = 450;
const WHEEL_COOLDOWN_MS = 650;
const SPRING = { type: "spring", stiffness: 240, damping: 30 } as const;

function RailButton({
  label,
  onClick,
  testId,
  active,
  children,
}: {
  label: string;
  onClick: () => void;
  testId?: string;
  active?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      data-testid={testId}
      onClick={onClick}
      aria-pressed={active}
      className="group flex flex-col items-center gap-1 text-white focus-visible:outline-none"
    >
      <motion.span
        whileHover={{ scale: 1.08 }}
        whileTap={{ scale: 0.85 }}
        className={`grid size-11 place-items-center rounded-full backdrop-blur-md transition-colors group-focus-visible:ring-2 group-focus-visible:ring-white ${active ? "bg-white text-ink" : "bg-white/15"}`}
      >
        {children}
      </motion.span>
      <span className="text-[10px] font-medium tracking-wide text-white/85">{label}</span>
    </button>
  );
}

export function Screen({ feed }: { feed: FeedState }) {
  const { current, personas, persona, setPersona, liked, showWhy, likeBurst, error } = feed;
  const throttled = error?.endsWith("-> 429");
  const lastWheel = useRef(0);
  const isLiked = current ? liked.has(current.video_id) : false;
  const personaLabel = personas.find((p) => p.user_id === persona)?.label ?? "New viewer";

  return (
    <div
      className="absolute inset-0 touch-none select-none"
      onWheel={(e) => {
        if (e.deltaY > 30 && performance.now() - lastWheel.current > WHEEL_COOLDOWN_MS) {
          lastWheel.current = performance.now();
          void feed.next();
        }
      }}
    >
      <AnimatePresence initial={false} mode="popLayout">
        {current ? (
          <motion.div
            key={current.video_id}
            data-testid="video-card"
            aria-label={`Video ${current.video_id}, ${tagName(current.card.primary_tag)}`}
            className="absolute inset-0 cursor-grab active:cursor-grabbing"
            initial={{ y: "100%" }}
            animate={{ y: 0 }}
            exit={{ y: "-100%", scale: 0.96, opacity: 0.5 }}
            transition={SPRING}
            drag="y"
            dragConstraints={{ top: 0, bottom: 0 }}
            dragElastic={{ top: 0.55, bottom: 0.08 }}
            onDragEnd={(_, info) => {
              if (info.offset.y < -SWIPE_PX || info.velocity.y < -SWIPE_VELOCITY) void feed.next();
            }}
            onDoubleClick={feed.like}
          >
            <Poster item={current} fresh={feed.freshIds.has(current.video_id)} />
          </motion.div>
        ) : (
          <motion.div
            key="empty"
            className="absolute inset-0 grid place-items-center bg-[#111] p-10 text-center text-sm text-white/70"
          >
            {throttled
              ? "Too many requests from your network. Try again in a minute."
              : error
                ? `Can't reach the API (${error}). Is the backend running?`
                : "Tuning your feed…"}
          </motion.div>
        )}
      </AnimatePresence>

      {/* top: For you + persona */}
      <div className="absolute inset-x-0 top-[6.5%] z-20 flex justify-center max-lg:top-4">
        <label className="relative flex items-center gap-1.5 rounded-full bg-black/25 px-3.5 py-1.5 text-[13px] text-white backdrop-blur-md">
          <span className="font-semibold">For you</span>
          <span className="text-white/50">·</span>
          <span className="max-w-[9rem] truncate text-white/80">{nameTags(personaLabel)}</span>
          <ChevronDown className="size-3.5 text-white/70" />
          <select
            data-testid="persona"
            aria-label="Watch as"
            value={persona ?? ""}
            onChange={(e) => setPersona(e.target.value === "" ? null : Number(e.target.value))}
            className="absolute inset-0 cursor-pointer opacity-0"
          >
            <option value="">New viewer (cold start)</option>
            {personas.map((p) => (
              <option key={p.user_id} value={p.user_id}>
                {nameTags(p.label)}
              </option>
            ))}
          </select>
        </label>
      </div>
      {error && current && (
        <p
          role="status"
          className="absolute inset-x-[8%] top-[12.5%] z-20 rounded-full bg-accent px-3 py-1 text-center text-[11px] text-white max-lg:top-14"
        >
          {throttled
            ? "Slow down: the demo server is rate-limiting you. Keep watching; it clears within a minute."
            : "Offline: your swipes aren't reaching the server. Retrying on the next one."}
        </p>
      )}

      {/* right rail */}
      <div className="absolute right-[4%] bottom-[16%] z-20 flex flex-col items-center gap-4">
        <RailButton label={isLiked ? "Liked" : "Like"} onClick={feed.like} active={isLiked}>
          <motion.span
            key={`h${isLiked}`}
            initial={{ scale: 0.6 }}
            animate={{ scale: 1 }}
            transition={{ type: "spring", stiffness: 500, damping: 15 }}
            className={isLiked ? "text-accent" : ""}
          >
            <Heart className="size-6" filled={isLiked} />
          </motion.span>
        </RailButton>
        <RailButton label="Why?" onClick={feed.toggleWhy} active={showWhy}>
          <Spark className="size-6" />
        </RailButton>
        <RailButton label="Next" onClick={() => void feed.next()} testId="next">
          <ChevronDown className="size-6" />
        </RailButton>
      </div>

      {/* like burst */}
      <AnimatePresence>
        {likeBurst > 0 && (
          <motion.div
            key={likeBurst}
            className="pointer-events-none absolute inset-0 z-20 grid place-items-center text-accent"
            initial={{ opacity: 1 }}
            animate={{ opacity: 0 }}
            transition={{ delay: 0.55, duration: 0.35 }}
          >
            <motion.span
              initial={{ scale: 0, rotate: -18 }}
              animate={{ scale: [0, 1.35, 1], rotate: [-18, 8, 0] }}
              transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
              className="drop-shadow-[0_8px_24px_rgba(255,90,31,0.6)]"
            >
              <Heart className="size-28" filled />
            </motion.span>
            {Array.from({ length: 8 }, (_, i) => {
              const a = (i / 8) * Math.PI * 2;
              return (
                <motion.span
                  key={i}
                  className="absolute size-2 rounded-full bg-accent"
                  initial={{ x: 0, y: 0, scale: 1 }}
                  animate={{ x: Math.cos(a) * 110, y: Math.sin(a) * 110, scale: 0 }}
                  transition={{ duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
                />
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>

      {/* why this? sheet */}
      <AnimatePresence>
        {showWhy && current && (
          <motion.div
            key="why"
            data-testid="why"
            initial={{ y: "105%" }}
            animate={{ y: 0 }}
            exit={{ y: "105%" }}
            transition={SPRING}
            className="absolute inset-x-[3%] bottom-[2.5%] z-30 rounded-[28px] bg-paper p-5 text-ink shadow-2xl"
          >
            <span className="mx-auto mb-3 block h-1 w-9 rounded-full bg-rule" aria-hidden />
            <p className="eyebrow">why this video</p>
            <p className="serif mt-1 text-[26px] leading-[1.05]">{nameTags(current.reason)}</p>
            <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-rule pt-3 font-mono text-[11px]">
              <div>
                <dt className="text-muted">rank score</dt>
                <dd className="text-base text-ink">{current.score.toFixed(3)}</dd>
              </div>
              <div>
                <dt className="text-muted">p(click)</dt>
                <dd className="text-base text-ink">
                  {current.p_click === null ? "—" : `${(current.p_click * 100).toFixed(0)}%`}
                </dd>
              </div>
            </dl>
            <p className="mt-3 text-[11px] leading-snug text-muted">
              Score = two-tower similarity + live share of your engagement on this tag.
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
