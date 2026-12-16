import type { Metadata } from "next";
import reportsJson from "@/lib/reports.json";
import { type CI, Num, Section, Table } from "@/components/results/parts";

export const metadata: Metadata = { title: "Results · Pulse Feed" };

// Every number on this page is read from reports/*.json, written by scripts in backend/.
/* eslint-disable @typescript-eslint/no-explicit-any */
const reports = reportsJson as Record<string, any>;

const ARM_LABELS: Record<string, string> = {
  A0_static_frozen_state: "Static model, no real-time state",
  A_static: "Static model + real-time user state",
  B_daily_retrain: "Daily full retrain",
  C_online_sparse_60min: "Online sparse updates, hourly",
  C_online_sparse_15min: "Online sparse updates, 15 min",
  C_online_sparse_360min: "Online sparse updates, 6 h",
  C_online_sparse_60min_no_expiry: "Online sparse, hourly, no ID expiry",
  C_online_full_60min: "Online full-parameter, hourly",
};

function verdict(d: CI): string {
  if (d.ci_low > 0) return "better (95% CI above 0)";
  if (d.ci_high < 0) return "worse (95% CI below 0)";
  return "no significant difference (CI spans 0)";
}

function Retrieval({ r }: { r: any }) {
  const m = r.metrics;
  return (
    <Section
      id="retrieval"
      kicker="stage 1 · candidate retrieval"
      title="The two-tower finds more of what users engage with than popularity does."
    >
      <Table
        head={["model", "Recall@50", "Recall@300"]}
        highlight={0}
        rows={[
          [
            "Two-tower + FAISS",
            <Num key="a" ci={m["recall@50"].two_tower} />,
            <Num key="b" ci={m["recall@300"].two_tower} />,
          ],
          [
            "Popularity",
            <Num key="a" ci={m["recall@50"].popularity} />,
            <Num key="b" ci={m["recall@300"].popularity} />,
          ],
          [
            "Random (expected)",
            m["recall@50"].random_expected.toFixed(3),
            m["recall@300"].random_expected.toFixed(3),
          ],
        ]}
      />
      <p className="mt-3 max-w-3xl text-sm text-muted">
        {r.split}; {r.n_users.toLocaleString()} users, {r.n_items.toLocaleString()} items, user
        state as of {r.user_state_as_of}. Brackets: 95% user-level bootstrap CI.
      </p>
    </Section>
  );
}

function Ranking({ r }: { r: any }) {
  const names = Object.keys(r.models);
  return (
    <Section
      id="ranking"
      kicker="stage 2 · ranking"
      title="Within a user's feed, the tower score plus live tag affinity ranks best."
    >
      <Table
        head={["model", "GAUC (click)", "NDCG@10", "AUC (click)", "AUC (long view)"]}
        highlight={names.findIndex((n) => n.startsWith("tower_affinity"))}
        rows={names.map((n) => {
          const x = r.models[n];
          return [
            n,
            <Num key="g" ci={x.gauc_click} />,
            <Num key="n" ci={x["ndcg@10"]} />,
            <Num key="a" ci={x.auc_click} />,
            <Num key="l" ci={x.auc_long_view} />,
          ];
        })}
      />
      <p className="mt-3 max-w-3xl text-sm text-muted">
        {r.split}, {r.n_rows.toLocaleString()} rows. Serving ranker: {r.serving_ranker},{" "}
        {r.selection}. LightGBM has the best global AUC but ranks worse within a user: it learns who
        clicks a lot, not what each user prefers.
      </p>
    </Section>
  );
}

function Freshness({ f }: { f: any }) {
  const arms = Object.keys(f.arms);
  const best = arms.reduce((a, b) =>
    f.arms[b].test.gauc_click.value > f.arms[a].test.gauc_click.value ? b : a,
  );
  return (
    <Section
      id="freshness"
      kicker="the headline experiment"
      title="Does updating the model online beat retraining it daily?"
    >
      <Table
        head={["arm", "GAUC (test)", "NDCG@10 (test)", "AUC (test)", "AUC (replay, prequential)"]}
        highlight={arms.indexOf(best)}
        rows={arms.map((a) => {
          const x = f.arms[a];
          return [
            ARM_LABELS[a] ?? a,
            <Num key="g" ci={x.test.gauc_click} />,
            <Num key="n" ci={x.test["ndcg@10"]} />,
            <Num key="a" ci={x.test.auc_click} />,
            <Num key="r" ci={x.replay_prequential.auc_click} />,
          ];
        })}
      />
      <h3 className="mt-8 font-mono text-[11px] uppercase tracking-widest text-muted">
        paired differences on the same test users
      </h3>
      <Table
        head={["comparison", "Δ GAUC", "Δ NDCG@10", "verdict (GAUC)"]}
        rows={Object.entries(f.paired_deltas_test).map(([k, d]: [string, any]) => [
          k
            .split(" - ")
            .map((s) => ARM_LABELS[s] ?? s)
            .join(" − "),
          <Num key="g" ci={d.gauc_click} digits={4} signed />,
          <Num key="n" ci={d["ndcg@10"]} digits={4} signed />,
          verdict(d.gauc_click),
        ])}
      />
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src="/freshness.png"
        alt="Per-day click AUC on the random-exposure test rows for each arm"
        width={1350}
        height={675}
        loading="lazy"
        className="mt-8 w-full rounded-xl border border-ink-3 bg-white"
      />
      <p className="mt-3 max-w-3xl text-sm text-muted">
        Each test row is scored by the model version live at its timestamp (prequential), with user
        history built from standard-policy events strictly before it. {f.test_rows.toLocaleString()}{" "}
        test rows, {f.replay_rows.toLocaleString()} replay rows, {f.bootstrap_samples} bootstrap
        samples.
      </p>
    </Section>
  );
}

function LoadTest({ l }: { l: any }) {
  return (
    <Section id="latency" kicker="serving" title="Real-time, measured on a laptop CPU.">
      <dl className="grid gap-6 sm:grid-cols-4">
        {[
          ["p95 /recommend", `${l.recommend_ms.p95} ms`],
          ["throughput", `${l.recommend_rps} req/s`],
          ["swipe → feed changes", l.state_freshness_ms ? `${l.state_freshness_ms.p50} ms` : "—"],
          [
            "events → new model",
            l.model_freshness.seconds !== null ? `${l.model_freshness.seconds} s` : "—",
          ],
        ].map(([k, v]) => (
          <div key={k}>
            <dt className="font-mono text-[11px] uppercase tracking-widest text-muted">{k}</dt>
            <dd className="mt-1 text-4xl font-bold tracking-tighter">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-6 max-w-3xl text-sm text-muted">
        {l.config.concurrent_users} concurrent simulated users for {l.config.duration_s}s, one
        uvicorn worker, in-memory bus, online trainer on. /recommend p50/p95/p99{" "}
        {l.recommend_ms.p50}/{l.recommend_ms.p95}/{l.recommend_ms.p99} ms; /events p95{" "}
        {l.events_ms.p95} ms; {l.errors} errors. {l.hardware.cpu}, {l.hardware.logical_cpus} logical
        CPUs.
      </p>
    </Section>
  );
}

export default function ResultsPage() {
  const { retrieval, ranking, freshness, loadtest } = reports;
  return (
    <div className="mx-auto w-full max-w-6xl px-5 py-12">
      <p className="font-mono text-[11px] uppercase tracking-widest text-muted">results</p>
      <h1 className="mt-2 max-w-4xl text-[clamp(2.25rem,6vw,4.5rem)] leading-[0.95] font-bold tracking-tighter">
        Measured on KuaiRand&apos;s random-exposure log, where the old recommender didn&apos;t pick
        what users saw.
      </h1>
      <p className="mt-6 max-w-2xl text-muted">
        Every number below is generated by a script in the repo and read from{" "}
        <code className="font-mono text-paper">reports/</code>. Negative results stay in.
      </p>
      {retrieval && <Retrieval r={retrieval} />}
      {ranking && <Ranking r={ranking} />}
      {freshness ? (
        <Freshness f={freshness} />
      ) : (
        <p className="text-muted">Freshness report not generated yet (make freshness).</p>
      )}
      {loadtest && <LoadTest l={loadtest} />}
    </div>
  );
}
