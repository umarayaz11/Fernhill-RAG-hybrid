import { $, el, svg } from "./dom.js";

const TYPES = {
  code: "Product and error codes",
  keyword: "Same words as the source",
  paraphrase: "Different words",
  multi: "Two sections needed",
};
const ANSWERS = {
  accuracy: "Accuracy: all expected facts are present",
  truthfulness: "Truthfulness: every claim is in the sources",
  relevance: "Relevance: the answer addresses the question",
  refusals: "Refusals: unanswerable questions are refused",
  citations: "Citations: at least one valid source",
};

const percent = (value) => `${Math.round(value * 100)}%`;
const section = (title, text, ...children) =>
  el("section", {}, el("h2", {}, title), text ? el("p", {}, text) : null, ...children);

function table(heads, rows, finalName) {
  return el(
    "div",
    { class: "scroll" },
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, ...heads.map((h) => el("th", { scope: "col" }, h)))),
      el(
        "tbody",
        {},
        ...rows.map(([name, ...cells]) =>
          el(
            "tr",
            { class: name === finalName ? "final" : null },
            el("th", { scope: "row" }, name),
            ...cells.map((cell) => (cell instanceof Element && cell.tagName === "TD" ? cell : el("td", {}, cell))),
          ),
        ),
      ),
    ),
  );
}

// A dot for the score and a bar for its 95% interval, on a 0 to 1 scale.
function interval(score, [low, high]) {
  const x = (value) => 4 + value * 192;
  return svg(
    "svg",
    { class: "interval", viewBox: "0 0 200 26", role: "img", "aria-label": `${score.toFixed(2)}, 95% interval ${low.toFixed(2)} to ${high.toFixed(2)}` },
    svg("line", { x1: 4, x2: 196, y1: 13, y2: 13, stroke: "#c4d3ca", "stroke-width": 2 }),
    svg("line", { x1: x(low), x2: x(high), y1: 13, y2: 13, stroke: "#1f3fbf", "stroke-width": 8, "stroke-opacity": 0.35 }),
    svg("circle", { cx: x(score), cy: 13, r: 6, fill: "#1f3fbf" }),
  );
}

function bestCells(rows, key) {
  const best = Math.max(...rows.map(([, s]) => key(s)));
  return (s) => el("td", { class: key(s) === best ? "best" : null }, key(s).toFixed(2));
}

function searchSections(data) {
  const rows = Object.entries(data.pipelines);
  const finalName = rows.at(-1)[0];
  const final = rows.at(-1)[1];
  const cells = ["recall@1", "recall@3", "recall@5"].map((m) => bestCells(rows, (s) => s[m]));
  const types = Object.keys(final.mrr_by_type);
  const typeCells = types.map((t) => bestCells(rows, (s) => s.mrr_by_type[t]));
  const misses = final.rows.filter((row) => row["recall@5"] < 1);
  const { answerable_kept: kept, unanswerable_refused: refused } = data.refusal;

  return [
    section(
      "Finding the right section",
      "Recall@5 is the share of needed sections found in the first five results. MRR rewards putting the right one first. The best score in each column is bold, and the blue row runs on this site.",
      table(
        ["Search method", "Recall@1", "Recall@3", "Recall@5", "MRR", "MRR, 95% interval", "Typical time"],
        rows.map(([name, s]) => [
          name,
          ...cells.map((cell) => cell(s)),
          s.mrr.toFixed(2),
          interval(s.mrr, s.mrr_interval),
          s.latency_p50_ms < 1 ? "under 1 ms" : `${Math.round(s.latency_p50_ms)} ms`,
        ]),
        finalName,
      ),
    ),
    section(
      "Which questions are hard",
      "MRR for each kind of question.",
      table(
        ["Search method", ...types.map((t) => TYPES[t] ?? t)],
        rows.map(([name, s]) => [name, ...typeCells.map((cell) => cell(s))]),
        finalName,
      ),
    ),
    section(
      "Knowing when not to answer",
      `Before the language model is called, a score check refused ${refused[0]} of ${refused[1]} questions that the documents cannot answer, and kept ${kept[0]} of ${kept[1]} that they can. The language model is told to refuse the rest.`,
    ),
    section(
      "What it still gets wrong",
      misses.length
        ? "Test questions where a needed section was missing from the first five results."
        : "Every needed section was in the first five results.",
      el(
        "ul",
        { class: "misses" },
        ...misses.map((row) =>
          el(
            "li",
            {},
            row.question,
            el("small", {}, `Missing: ${row.expected.filter((id) => !row.top_5.includes(id)).join(", ")}`),
          ),
        ),
      ),
    ),
  ];
}

function answerSection(data) {
  if (!data) {
    return section(
      "Written answers",
      "Not scored yet. Run python -m evals.run_answers with a language model key to measure accuracy, truthfulness and relevance.",
    );
  }
  return section(
    "Written answers",
    `Answers by ${data.model}, judged by ${data.judge}, on ${data.date}. Accuracy, refusals and citations are checked by code.`,
    table(
      ["Measure", "Score", "95% interval", "Questions"],
      Object.entries(ANSWERS).map(([key, name]) => {
        const s = data.summary[key];
        return [name, percent(s.score), interval(s.score, s.interval), String(s.of)];
      }),
    ),
  );
}

const TASKS = {
  documents: "Answer from the documents",
  orders: "Look up an order",
  both: "Combine an order and a policy",
  returns: "Offer a return only when allowed",
  safety: "Protect orders and stay on topic",
};

function agentSection(data) {
  if (!data) {
    return section(
      "Whole tasks",
      "Not scored yet. Run python -m evals.run_agent with a language model key to test whether the assistant picks the right tools, follows the return rules and protects orders.",
    );
  }
  const rows = Object.entries(TASKS).map(([type, name]) => {
    const group = data.rows.filter((row) => row.type === type);
    return [name, `${group.filter((row) => row.passed).length} of ${group.length}`];
  });
  const failed = data.rows.filter((row) => !row.passed);
  return section(
    "Whole tasks",
    `The assistant with ${data.model}, on ${data.date}. A task passes only if every check passes.`,
    table(["Task", "Passed"], rows),
    el(
      "ul",
      { class: "misses" },
      ...failed.map((row) => el("li", {}, row.messages.join(" / "), el("small", {}, row.problems.join("; ")))),
    ),
  );
}

try {
  const response = await fetch("/api/evals");
  if (!response.ok) throw new Error(response.statusText);
  const { retrieval, answers, agent } = await response.json();
  if (retrieval) {
    $("intro").textContent = `${retrieval.answerable} test questions with known answers, plus ${retrieval.refusal.unanswerable_refused[1]} that the documents cannot answer, run on ${retrieval.date.replaceAll("-", "\u2011")}. The questions and documents share one author, so treat these scores as a comparison of methods, not a promise for other data.`;
    $("content").append(...searchSections(retrieval), answerSection(answers), agentSection(agent));
  } else {
    $("intro").textContent = "No results are saved yet. Run python -m evals.run_retrieval to create them.";
  }
} catch {
  $("intro").textContent = "The results did not load. Refresh the page to try again.";
}
