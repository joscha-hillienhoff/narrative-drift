import { Link } from "react-router";

import type { Counts, RunSummary, System } from "../api";
import { PageHeader } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { count, day, decimal, period, usd } from "../format";
import { useLayout } from "../layoutContext";
import { href } from "../routes";
import { useApi } from "../useApi";

const COUNT_NAMES: [keyof Counts, string][] = [
  ["articles", "Articles"],
  ["embeddings", "Embeddings"],
  ["runs", "Runs"],
  ["checkpoints", "Checkpoints"],
  ["topic_labels", "Topic labels"],
  ["signals", "Shift signals"],
  ["interpretations", "Interpretations"],
  ["llm_calls", "LLM calls"],
];

function RunsTable({ runs }: { runs: RunSummary[] }) {
  if (runs.length === 0) return <Empty title="No topic runs yet" />;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Run</th>
            <th>Period</th>
            <th className="hide-narrow">Embedding model</th>
            <th>Range</th>
            <th className="num">Checkpoints</th>
            <th className="num">Shifts</th>
            <th className="num">Interpreted</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.name}>
              <td>
                <Link to={href.topics(run.name)}>{run.name}</Link>
              </td>
              <td>{run.period ?? "-"}</td>
              <td className="hide-narrow">{run.embedding_model ?? "-"}</td>
              <td className="nowrap">{period(run.first_period_start, run.last_period_end)}</td>
              <td className="num">{count(run.checkpoints)}</td>
              <td className="num">{count(run.signals)}</td>
              <td className="num">{count(run.interpreted_signals)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function CostTable({ costs }: { costs: System["costs"] }) {
  if (costs.rows.length === 0) {
    return (
      <Empty title="No LLM calls recorded">
        <p>
          Labels and interpretations are optional; <code>narrative-drift label</code> and{" "}
          <code>narrative-drift interpret</code> record every call here.
        </p>
      </Empty>
    );
  }
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Provider</th>
            <th>Model</th>
            <th>Purpose</th>
            <th className="num">Calls</th>
            <th className="num hide-narrow">Replayed</th>
            <th className="num hide-narrow">Input tokens</th>
            <th className="num hide-narrow">Output tokens</th>
            <th className="num hide-narrow">Mean latency</th>
            <th className="num">Cost</th>
          </tr>
        </thead>
        <tbody>
          {costs.rows.map((row) => (
            <tr key={`${row.provider} ${row.model} ${row.purpose}`}>
              <td>{row.provider}</td>
              <td>{row.model}</td>
              <td>{row.purpose}</td>
              <td className="num">{count(row.calls)}</td>
              <td className="num hide-narrow">{count(row.cache_hits)}</td>
              <td className="num hide-narrow">{count(row.input_tokens)}</td>
              <td className="num hide-narrow">{count(row.output_tokens)}</td>
              <td className="num hide-narrow">{decimal(row.mean_latency_ms, 0)} ms</td>
              <td className="num">
                {usd(row.cost_usd)}
                {row.unpriced > 0 && <span className="muted"> ({row.unpriced} unpriced)</span>}
              </td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th colSpan={3}>Total</th>
            <td className="num">{count(costs.calls)}</td>
            <td className="num hide-narrow">{count(costs.cache_hits)}</td>
            <td className="num hide-narrow">{count(costs.input_tokens)}</td>
            <td className="num hide-narrow">{count(costs.output_tokens)}</td>
            <td className="hide-narrow" />
            <td className="num">
              <strong>{usd(costs.cost_usd)}</strong>
              {costs.unpriced > 0 && <span className="muted"> ({costs.unpriced} unpriced)</span>}
            </td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

export function SystemPage() {
  const system = useApi<System>("/system");
  const { runs } = useLayout();
  return (
    <>
      <PageHeader title="System" />
      <Async state={system} label="Loading system summary">
        {(data) => (
          <>
            <p className="muted">
              Version {data.version}
              {data.latest_checkpoint && (
                <>
                  {" "}
                  · latest checkpoint {day(data.latest_checkpoint.period_start)} in run{" "}
                  <Link to={href.topics(data.latest_checkpoint.run)}>
                    {data.latest_checkpoint.run}
                  </Link>
                </>
              )}
            </p>
            <section aria-labelledby="counts">
              <h2 id="counts">Rows</h2>
              <dl className="stats">
                {COUNT_NAMES.map(([key, name]) => (
                  <div key={key} className="stat">
                    <dt>{name}</dt>
                    <dd>{count(data.counts[key])}</dd>
                  </div>
                ))}
              </dl>
            </section>
            <section aria-labelledby="runs">
              <h2 id="runs">Runs</h2>
              <Async state={runs} label="Loading runs">
                {(items) => <RunsTable runs={items} />}
              </Async>
            </section>
            <section aria-labelledby="costs">
              <h2 id="costs">LLM costs</h2>
              <p className="muted">
                Replayed and local calls cost nothing; paid calls show the cost the provider
                reported.
              </p>
              <CostTable costs={data.costs} />
            </section>
          </>
        )}
      </Async>
    </>
  );
}
