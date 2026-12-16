import { Reveal } from "@/components/ui/Reveal";

export type CI = { value: number; ci_low: number; ci_high: number; n_users?: number };

export function Num({
  ci,
  digits = 3,
  signed = false,
}: {
  ci?: CI | null;
  digits?: number;
  signed?: boolean;
}) {
  if (!ci) return <span className="text-muted">—</span>;
  const f = (x: number) => (signed && x > 0 ? "+" : "") + x.toFixed(digits);
  return (
    <span className="whitespace-nowrap">
      {f(ci.value)}
      <span className="ml-1.5 text-[11px] text-muted">
        {f(ci.ci_low)} – {f(ci.ci_high)}
      </span>
    </span>
  );
}

export function Section({
  id,
  n,
  kicker,
  title,
  children,
}: {
  id: string;
  n: string;
  kicker: string;
  title: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section
      aria-labelledby={id}
      className="grid gap-8 border-t border-ink py-16 lg:grid-cols-[minmax(0,4fr)_minmax(0,8fr)]"
    >
      <Reveal>
        <p className="eyebrow">
          <span className="text-accent">{n}</span> — {kicker}
        </p>
        <h2
          id={id}
          className="serif mt-3 text-[clamp(2rem,3.6vw,3.25rem)] leading-[0.98] tracking-tight"
        >
          {title}
        </h2>
      </Reveal>
      <Reveal delay={0.1} className="min-w-0">
        {children}
      </Reveal>
    </section>
  );
}

export function Table({
  head,
  rows,
  highlight,
}: {
  head: string[];
  rows: React.ReactNode[][];
  highlight?: number;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse font-mono text-[13px]">
        <thead>
          <tr className="border-b border-ink text-left">
            {head.map((h) => (
              <th key={h} scope="col" className="eyebrow py-3 pr-4 font-normal">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr
              key={i}
              className={`border-b border-rule transition-colors hover:bg-paper-2 ${i === highlight ? "bg-accent/10" : ""}`}
            >
              {r.map((c, j) => (
                <td
                  key={j}
                  className={`py-3.5 pr-4 align-top ${j === 0 ? "font-sans text-[14px] text-ink" : "text-ink-2"}`}
                >
                  {j === 0 && i === highlight && (
                    <span className="mr-2 inline-block size-1.5 rounded-full bg-accent align-middle" />
                  )}
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Note({ children }: { children: React.ReactNode }) {
  return <p className="mt-5 max-w-[68ch] text-[14px] leading-relaxed text-muted">{children}</p>;
}
