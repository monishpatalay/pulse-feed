import type { Metadata } from "next";
import { DailyChart, type Series } from "@/components/results/DailyChart";
import { type CI, Note, Num, Section, Table } from "@/components/results/parts";
import { Reveal } from "@/components/ui/Reveal";
import reportsJson from "@/lib/reports.json";

export const metadata: Metadata = { title: "Results · Pulse" };

// Every number on this page is read from reports/*.json, written by scripts in backend/.
/* eslint-disable @typescript-eslint/no-explicit-any */
const reports = reportsJson as Record<string, any>;

const ARM_LABELS: Record<string, string> = {
  A0_static_frozen_state: "Static model, frozen user state",
  A_static: "Static model + live user state",
  B_daily_retrain: "Daily full retrain",
  C_online_sparse_60min: "Online updates, hourly",
  C_online_sparse_15min: "Online updates, every 15 min",
  C_online_sparse_360min: "Online updates, every 6 h",
  C_online_sparse_60min_no_expiry: "Online hourly, no ID expiry",
  C_online_full_60min: "Online full-parameter, hourly",
};
const CHART: Record<string, { color: string; dashed?: boolean }> = {
  A0_static_frozen_state: { color: "#b3a996", dashed: true },
  A_static: { color: "#15130f" },
  B_daily_retrain: { color: "#1f6f4a" },
  C_online_sparse_60min: { color: "#ff5a1f" },
  C_online_full_60min: { color: "#ff9d73", dashed: true },
};

function Verdict({ d }: { d: CI }) {
  const [text, cls] =
    d.ci_low > 0
      ? ["better", "bg-good text-paper"]
      : d.ci_high < 0
        ? ["worse", "bg-accent text-paper"]
        : ["no difference", "border border-rule text-muted"];
  return <span className={`rounded-full px-2.5 py-0.5 font-sans text-[12px] ${cls}`}>{text}</span>;
}

function Retrieval({ r }: { r: any }) {
  const m = r.metrics;
  return (
    <Section
      id="retrieval"
      n="01"
      kicker="candidate retrieval"
      title={
        <>
          The two-tower finds <em>more</em> of what people engage with.
        </>
      }
    >
      <Table
        head={["model", "recall@50", "recall@300"]}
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
      <Note>
        {r.split}. {r.n_users.toLocaleString()} users, {r.n_items.toLocaleString()} items, user
        state as of the {r.user_state_as_of}. Small figures: 95% interval from a user-level
        bootstrap.
      </Note>
    </Section>
  );
}

function Ranking({ r }: { r: any }) {
  const names = Object.keys(r.models);
  return (
    <Section
      id="ranking"
      n="02"
      kicker="ranking"
      title={
        <>
          Inside one person&apos;s feed, <em>live taste</em> beats the gradient-boosted model.
        </>
      }
    >
      <Table
        head={["model", "GAUC", "NDCG@10", "AUC click", "AUC long view"]}
        highlight={names.findIndex((n) => n.startsWith("tower_affinity"))}
        rows={names.map((n) => {
          const x = r.models[n];
          return [
            n.replaceAll("_", " "),
            <Num key="g" ci={x.gauc_click} />,
            <Num key="n" ci={x["ndcg@10"]} />,
            <Num key="a" ci={x.auc_click} />,
            <Num key="l" ci={x.auc_long_view} />,
          ];
        })}
      />
      <Note>
        {r.n_rows.toLocaleString()} random-exposure rows. Serving ranker: {r.serving_ranker},{" "}
        {r.selection}. LightGBM has the best global AUC but ranks worse within a user: it learns who
        clicks a lot, not what each person prefers.
      </Note>
    </Section>
  );
}

function Freshness({ f }: { f: any }) {
  const arms = Object.keys(f.arms);
  const series: Series[] = f.plot_arms.map((a: string) => ({
    name: a,
    label: ARM_LABELS[a] ?? a,
    values: f.arms[a].daily_test_auc,
    ...CHART[a],
  }));
  return (
    <Section
      id="freshness"
      n="03"
      kicker="the headline experiment"
      title={
        <>
          Online updates <em className="text-accent">lost</em> to a model that never changed.
        </>
      }
    >
      <p className="max-w-[60ch] text-[17px] leading-relaxed text-ink-2">
        Updating embeddings every hour from the stream predicts the replayed log best, but on random
        exposure it is worse than both daily retraining and a static model. The stream comes from
        the old recommender, so fast updates learn its exposure bias. What does help is live{" "}
        <em>user state</em>, which needs no retraining at all.
      </p>
      <div className="mt-10">
        <DailyChart series={series} />
      </div>
      <h3 className="eyebrow mt-14">paired difference on the same test users</h3>
      <div className="mt-3">
        <Table
          head={["comparison", "Δ GAUC", "Δ NDCG@10", "verdict"]}
          rows={Object.entries(f.paired_deltas_test).map(([k, d]: [string, any]) => [
            k
              .split(" - ")
              .map((s) => ARM_LABELS[s] ?? s)
              .join("  vs  "),
            <Num key="g" ci={d.gauc_click} digits={4} signed />,
            <Num key="n" ci={d["ndcg@10"]} digits={4} signed />,
            <Verdict key="v" d={d.gauc_click} />,
          ])}
        />
      </div>
      <h3 className="eyebrow mt-14">every arm</h3>
      <div className="mt-3">
        <Table
          head={["arm", "GAUC", "NDCG@10", "AUC", "AUC on replay"]}
          highlight={arms.indexOf("A_static")}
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
      </div>
      <Note>
        Each row is scored by the model version live at its timestamp (prequential), with history
        from events strictly before it. {f.test_rows.toLocaleString()} test rows,{" "}
        {f.replay_rows.toLocaleString()} replay rows, {f.bootstrap_samples} bootstrap samples.
      </Note>
    </Section>
  );
}

function LoadTest({ l }: { l: any }) {
  const stats: [string, string, string][] = [
    ["p95 /recommend", `${l.recommend_ms.p95}`, "ms"],
    ["throughput", `${l.recommend_rps}`, "req/s"],
    ["swipe → feed", l.state_freshness_ms ? `${l.state_freshness_ms.p50}` : "—", "ms"],
    [
      "events → new model",
      l.model_freshness.seconds !== null ? `${l.model_freshness.seconds}` : "—",
      "s",
    ],
  ];
  return (
    <Section
      id="latency"
      n="04"
      kicker="serving"
      title={
        <>
          Real time, on a <em>laptop</em> CPU.
        </>
      }
    >
      <dl className="grid grid-cols-2 gap-y-10 sm:grid-cols-4">
        {stats.map(([k, v, u]) => (
          <div key={k} className="border-l border-rule pl-5 first:border-l-0 first:pl-0">
            <dt className="eyebrow">{k}</dt>
            <dd className="serif mt-2 text-[clamp(2.75rem,5vw,4.5rem)] leading-none">
              {v}
              <span className="ml-1 font-sans text-sm text-muted">{u}</span>
            </dd>
          </div>
        ))}
      </dl>
      <Note>
        {l.config.concurrent_users} simulated users for {l.config.duration_s} s against one uvicorn
        worker with the online trainer running. /recommend p50 / p95 / p99: {l.recommend_ms.p50} /{" "}
        {l.recommend_ms.p95} / {l.recommend_ms.p99} ms; /events p95 {l.events_ms.p95} ms; {l.errors}{" "}
        errors. {l.hardware.cpu}, {l.hardware.logical_cpus} logical CPUs.
      </Note>
    </Section>
  );
}

export default function ResultsPage() {
  const { retrieval, ranking, freshness, loadtest } = reports;
  return (
    <div className="mx-auto w-full max-w-[1440px] px-5 pt-12 pb-24 lg:px-10">
      <Reveal>
        <p className="eyebrow">03 — results</p>
        <h1 className="serif mt-3 max-w-[16ch] text-[clamp(3rem,8vw,7.5rem)] leading-[0.88] tracking-tight">
          Measured where the old algorithm <em className="text-accent">didn&apos;t choose</em>.
        </h1>
        <p className="mt-8 max-w-[56ch] text-[17px] leading-relaxed text-ink-2">
          KuaiRand includes a log of videos shown at random, free of the feedback loop every
          recommender creates. All numbers below are measured there, generated by scripts in the
          repo and read from <code className="font-mono text-[14px]">reports/</code>. Negative
          results stay in.
        </p>
      </Reveal>
      <div className="mt-16">
        {retrieval && <Retrieval r={retrieval} />}
        {ranking && <Ranking r={ranking} />}
        {freshness ? (
          <Freshness f={freshness} />
        ) : (
          <p className="text-muted">Freshness report not generated yet (make freshness).</p>
        )}
        {loadtest && <LoadTest l={loadtest} />}
      </div>
    </div>
  );
}
