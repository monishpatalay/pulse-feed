export type CI = { value: number; ci_low: number; ci_high: number; n_users?: number };

export const isCI = (v: unknown): v is CI =>
  typeof v === "object" && v !== null && "value" in v && "ci_low" in v;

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
        [{f(ci.ci_low)}, {f(ci.ci_high)}]
      </span>
    </span>
  );
}

export function Section({
  id,
  kicker,
  title,
  children,
}: {
  id: string;
  kicker: string;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section aria-labelledby={id} className="border-t border-ink-3 py-12">
      <p className="font-mono text-[11px] uppercase tracking-widest text-pulse">{kicker}</p>
      <h2 id={id} className="mt-2 max-w-3xl text-3xl font-bold tracking-tight">
        {title}
      </h2>
      <div className="mt-6">{children}</div>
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
    <div className="overflow-x-auto rounded-xl border border-ink-3">
      <table className="w-full border-collapse font-mono text-sm">
        <thead className="bg-ink-2 text-left text-[11px] uppercase tracking-widest text-muted">
          <tr>
            {head.map((h) => (
              <th key={h} scope="col" className="px-4 py-3 font-normal">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={`border-t border-ink-3 ${i === highlight ? "bg-pulse/10" : ""}`}>
              {r.map((c, j) => (
                <td key={j} className={`px-4 py-3 ${j === 0 ? "font-display text-paper" : ""}`}>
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
