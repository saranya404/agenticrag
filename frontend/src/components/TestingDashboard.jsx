import { Fragment, useEffect, useState } from "react";
import { getEvaluationStatus, getLatestEvaluation, startEvaluation } from "../api";

const METRICS = [
  ["answer_relevancy", "Answer Relevancy", "Does the answer address the question?"],
  ["faithfulness", "Faithfulness", "Is the answer supported by the retrieved text?"],
  ["contextual_precision", "Contextual Precision", "Are the useful chunks ranked first?"],
  ["contextual_recall", "Contextual Recall", "Did retrieval bring back everything needed?"],
];

const format = (score) => (score == null ? "n/a" : score.toFixed(2));

function scoreColor(score, threshold) {
  if (score == null) return "text-slate-400";
  return score >= threshold ? "text-green-700" : "text-red-700";
}

export default function TestingDashboard() {
  const [report, setReport] = useState(null);
  const [status, setStatus] = useState({ running: false, done: 0, total: 0, error: null });
  const [limit, setLimit] = useState(3);
  const [message, setMessage] = useState("");
  const [open, setOpen] = useState(null);

  async function loadReport() {
    try {
      setReport(await getLatestEvaluation());
    } catch {
      setReport(null); // no report yet
    }
  }

  useEffect(() => {
    loadReport();
    getEvaluationStatus().then(setStatus).catch(() => {});
  }, []);

  // While a run is in progress, ask the backend for its status every 3 seconds
  useEffect(() => {
    if (!status.running) return;
    const timer = setInterval(async () => {
      try {
        const next = await getEvaluationStatus();
        setStatus(next);
        if (!next.running) loadReport();
      } catch (error) {
        setMessage(error.message);
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [status.running]);

  async function run() {
    setMessage("");
    try {
      await startEvaluation(limit);
      setStatus({ running: true, done: 0, total: 0, error: null });
    } catch (error) {
      setMessage(error.message);
    }
  }

  return (
    <div className="space-y-6">
      <section className="rounded-lg border bg-white p-4">
        <h2 className="font-semibold">RAG evaluation (DeepEval)</h2>
        <p className="mt-1 text-sm text-slate-600">
          Runs the golden dataset through the agent and scores the results. Each case uses many
          Gemini calls, so start with a few.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <label className="text-sm">
            Test cases{" "}
            <input
              type="number" min="1" value={limit}
              onChange={(event) => setLimit(event.target.value)}
              className="w-20 rounded-md border px-2 py-1"
            />
          </label>
          <button onClick={run} disabled={status.running}
            className="rounded-md bg-slate-900 px-4 py-2 text-sm text-white disabled:opacity-50">
            {status.running ? "Running..." : "Run evaluation"}
          </button>
          {status.running && (
            <span className="text-sm text-slate-600">
              {status.total > 0 ? `Evaluated ${status.done} of ${status.total}` : "Starting..."}
            </span>
          )}
        </div>
        {status.error && <p className="mt-3 text-sm text-red-700">Last run failed: {status.error}</p>}
        {message && <p className="mt-3 text-sm text-red-700">{message}</p>}

        <details className="mt-4 text-sm text-slate-600">
          <summary className="cursor-pointer">What do the metrics mean?</summary>
          <ul className="mt-2 list-disc pl-5">
            {METRICS.map(([key, name, description]) => (
              <li key={key}><span className="font-medium">{name}:</span> {description}</li>
            ))}
          </ul>
        </details>
      </section>

      {!report && <p className="text-sm text-slate-500">No evaluation results yet. Run one above.</p>}

      {report && (
        <>
          <section>
            <p className="mb-2 text-xs text-slate-500">
              {report.document_name} · {new Date(report.run_at).toLocaleString()} · pass threshold {report.threshold}
            </p>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {METRICS.map(([key, name]) => (
                <div key={key} className="rounded-lg border bg-white p-4">
                  <p className="text-xs text-slate-500">{name}</p>
                  <p className={`mt-1 text-2xl font-semibold ${scoreColor(report.summary.average_scores[key], report.threshold)}`}>
                    {format(report.summary.average_scores[key])}
                  </p>
                </div>
              ))}
            </div>
            <p className="mt-3 text-sm text-slate-700">
              {report.summary.cases_all_passed} of {report.summary.total_cases} test cases passed all four metrics.
            </p>
          </section>

          <section className="overflow-x-auto rounded-lg border bg-white">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-100 text-xs uppercase text-slate-600">
                <tr>
                  <th className="p-2">Question</th>
                  {METRICS.map(([key, name]) => <th key={key} className="p-2">{name}</th>)}
                </tr>
              </thead>
              <tbody>
                {report.cases.map((testCase, index) => (
                  <Fragment key={index}>
                    <tr onClick={() => setOpen(open === index ? null : index)}
                      className="cursor-pointer border-t hover:bg-slate-50">
                      <td className="p-2">{testCase.question}</td>
                      {METRICS.map(([key]) => (
                        <td key={key} className={`p-2 font-mono ${scoreColor(testCase.metrics[key].score, report.threshold)}`}>
                          {format(testCase.metrics[key].score)}
                        </td>
                      ))}
                    </tr>
                    {open === index && (
                      <tr className="bg-slate-50">
                        <td colSpan={5} className="space-y-2 p-3 text-xs">
                          <p><span className="font-semibold">Expected:</span> {testCase.expected_answer}</p>
                          <p className="whitespace-pre-wrap"><span className="font-semibold">Actual:</span> {testCase.actual_answer}</p>
                          {METRICS.map(([key, name]) => (
                            <p key={key}><span className="font-semibold">{name}:</span> {testCase.metrics[key].reason}</p>
                          ))}
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
}