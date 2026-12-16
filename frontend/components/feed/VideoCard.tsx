import type { Card } from "@/lib/api";
import { tagHue } from "@/lib/api";

const fmt = new Intl.NumberFormat("en", { notation: "compact" });

/** KuaiRand ships no video files, so a card is a poster built from the item's real metadata. */
export function VideoCard({
  item,
  showWhy,
  liked,
  fresh,
}: {
  item: Card;
  showWhy: boolean;
  liked: boolean;
  fresh: boolean;
}) {
  const { card } = item;
  const hue = tagHue(card.primary_tag);
  return (
    <article
      data-testid="video-card"
      aria-label={`Video ${item.video_id}, tag ${card.primary_tag}`}
      className="relative flex h-full w-full flex-col justify-between overflow-hidden rounded-[28px] p-6 shadow-2xl shadow-black/60"
      style={{
        background: `radial-gradient(120% 80% at 20% 10%, hsl(${hue} 85% 58%) 0%, hsl(${(hue + 40) % 360} 70% 28%) 45%, #0c0c10 100%)`,
      }}
    >
      <div className="flex items-start justify-between font-mono text-[11px] uppercase tracking-widest text-paper/80">
        <span>video {item.video_id}</span>
        {fresh && (
          <span className="rounded-full bg-live/90 px-2 py-0.5 text-ink">re-ranked just now</span>
        )}
      </div>

      <div>
        <p className="font-display text-[clamp(5rem,22vw,9rem)] leading-[0.8] font-bold tracking-tighter text-paper mix-blend-overlay">
          #{card.primary_tag}
        </p>
        <ul className="mt-4 flex flex-wrap gap-2">
          {card.tags.map((t) => (
            <li
              key={t}
              className="rounded-full border border-paper/30 px-2.5 py-0.5 font-mono text-xs"
            >
              #{t}
            </li>
          ))}
        </ul>
      </div>

      <div className="space-y-3">
        <dl className="grid grid-cols-3 gap-2 font-mono text-xs">
          <div>
            <dt className="text-paper/60">length</dt>
            <dd className="text-base">{card.duration_s.toFixed(0)}s</dd>
          </div>
          <div>
            <dt className="text-paper/60">views</dt>
            <dd className="text-base">{fmt.format(card.views)}</dd>
          </div>
          <div>
            <dt className="text-paper/60">click rate</dt>
            <dd className="text-base">{(card.ctr * 100).toFixed(0)}%</dd>
          </div>
        </dl>
        {showWhy && (
          <p
            data-testid="why"
            className="rounded-2xl bg-ink/75 p-3 text-sm leading-snug backdrop-blur"
          >
            <span className="font-mono text-[11px] uppercase tracking-widest text-live">
              why this?
            </span>
            <br />
            {item.reason}
            <span className="mt-1 block font-mono text-[11px] text-muted">
              score {item.score.toFixed(3)}
              {item.p_click !== null && ` · p(click) ${(item.p_click * 100).toFixed(0)}%`}
            </span>
          </p>
        )}
      </div>

      {liked && (
        <span aria-hidden className="absolute right-6 bottom-24 text-5xl text-pulse">
          ♥
        </span>
      )}
    </article>
  );
}
