import { $, el, svg } from "./dom.js";

const ROWS = 8; // positions drawn one by one; lower ones share the last row
const ROW = 46; // must match --row in style.css
const USED = 5;

const TITLES = {
  answered: "Answer",
  passages: "Closest sections",
  refused: "Not in the documents",
};

$("examples").addEventListener("click", (event) => {
  if (event.target.tagName !== "BUTTON") return;
  $("question").value = event.target.textContent;
  $("form").requestSubmit();
});

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("submit").disabled) return;
  $("submit").disabled = true;
  $("submit").textContent = "Searching";
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: $("question").value }),
    });
    const data = await response.json().catch(() => null);
    if (response.ok && data) show(data);
    else if (response.status === 422) showError("Write a question of 3 to 300 characters.");
    else showError(typeof data?.detail === "string" ? data.detail : "The server returned an error. Try again in a minute.");
  } catch {
    showError("The server did not respond. Check your connection and ask again.");
  } finally {
    $("submit").disabled = false;
    $("submit").textContent = "Ask";
  }
});

function showError(message) {
  $("answer-title").textContent = "The question was not answered";
  $("answer").textContent = message;
  $("notice").hidden = true;
  $("sources").replaceChildren();
  $("route").hidden = true;
  $("result").hidden = false;
}

function show(data) {
  $("answer-title").textContent = TITLES[data.status];
  $("answer").replaceChildren(...withCitations(data.answer));
  $("notice").textContent = data.notice ?? "";
  $("notice").hidden = !data.notice;
  $("sources").replaceChildren(...sourceList(data));
  $("route").hidden = false;
  drawRoute(data.ranking, data.status !== "refused");
  const search = Object.entries(data.timings_ms)
    .filter(([step]) => step !== "answer")
    .reduce((total, [, ms]) => total + ms, 0);
  const writing = data.timings_ms.answer;
  $("timing").textContent =
    `Search took ${Math.round(search)} ms` +
    (writing ? ` and writing the answer took ${(writing / 1000).toFixed(1)} s.` : ".");
  $("result").hidden = false;
}

function withCitations(text) {
  return text.split(/(\[\d+\])/).map((part) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return part;
    return el(
      "a",
      {
        class: "cite",
        href: `#source-${match[1]}`,
        "aria-label": `Source ${match[1]}`,
        onclick: () => ($(`source-${match[1]}`).open = true),
      },
      match[1],
    );
  });
}

function sourceList(data) {
  if (!data.sources.length) return [];
  return [
    el("h3", {}, "Sources"),
    ...data.sources.map((source, index) => {
      const open = data.status === "passages" ? index === 0 : false;
      return el(
        "details",
        { id: `source-${index + 1}`, open },
        el(
          "summary",
          {},
          el("b", {}, String(index + 1)),
          el("span", {}, source.heading, el("small", {}, `${source.title}, updated ${source.updated.replaceAll("-", "\u2011")}`)),
        ),
        el("div", { class: "body" }, ...formatText(source.text)),
      );
    }),
  ];
}

// The documents contain only paragraphs and tables.
function formatText(text) {
  return text.split(/\n\s*\n/).map((block) => {
    const lines = block.trim().split("\n");
    if (!lines[0].startsWith("|")) return el("p", {}, lines.join(" "));
    const [head, , ...rows] = lines.map((line) =>
      line.split("|").slice(1, -1).map((cell) => cell.trim()),
    );
    const row = (cells, tag) => el("tr", {}, ...cells.map((cell) => el(tag, {}, cell)));
    return el(
      "div",
      { class: "scroll" },
      el("table", {}, el("thead", {}, row(head, "th")), el("tbody", {}, ...rows.map((r) => row(r, "td")))),
    );
  });
}

function drawRoute(ranking, answered) {
  const items = ranking.slice(0, ROWS);
  // Drawn at its real size so that rows line up with the labels beside them.
  const width = matchMedia("(max-width: 520px)").matches ? 212 : 288;
  const column = width / 4;
  const y = (rank) => (Math.min(rank, ROWS + 1) - 0.5) * ROW;
  const chart = svg("svg", {
    width,
    height: (ROWS + 1) * ROW,
    role: "img",
    "aria-label": "Position of each section after keyword search, meaning search, merging and reranking",
  });

  const groups = items.map((item, index) => {
    const used = answered && index < USED;
    const stops = [item.bm25, item.embeddings, item.fused, item.reranked]
      .map((rank, step) => ({ rank, x: (step + 0.5) * column }))
      .filter((stop) => stop.rank);
    const path = stops
      .map(({ rank, x }, i) => {
        if (!i) return `M${x} ${y(rank)}`;
        const before = stops[i - 1];
        const middle = (before.x + x) / 2;
        return `C${middle} ${y(before.rank)} ${middle} ${y(rank)} ${x} ${y(rank)}`;
      })
      .join("");
    return svg(
      "g",
      { class: `route-g${used ? " used" : ""}` },
      svg("path", { class: "route-line", d: path }),
      ...stops.flatMap(({ rank, x }) =>
        rank > ROWS
          ? [svg("circle", { class: "route-dot", cx: x, cy: y(rank), r: 6 })]
          : [
              svg("circle", { class: "route-dot", cx: x, cy: y(rank), r: 13 }),
              svg("text", { class: "route-num", x, y: y(rank) }, String(rank)),
            ],
      ),
    );
  });
  chart.append(...[...groups].reverse()); // used sections on top

  let pinned = null;
  const focus = (index) => {
    chart.classList.toggle("focused", index != null);
    groups.forEach((group, i) => group.classList.toggle("on", i === index));
  };
  const place = (rank) => (rank ? `position ${rank}` : "not found");
  const labels = el(
    "ol",
    { class: "route-labels" },
    ...items.map((item, index) =>
      el(
        "li",
        { class: answered && index < USED ? "used" : null },
        el(
          "button",
          {
            type: "button",
            "aria-pressed": "false",
            title: `${item.title}: ${item.heading}. Keywords: ${place(item.bm25)}. Meaning: ${place(item.embeddings)}.`,
            onmouseenter: () => focus(index),
            onmouseleave: () => focus(pinned),
            onclick: () => {
              pinned = pinned === index ? null : index;
              focus(pinned);
              labels.querySelectorAll("button").forEach((button, i) =>
                button.setAttribute("aria-pressed", String(i === pinned)),
              );
            },
          },
          el("span", {}, item.heading),
          el("span", {}, item.title.replace(/ manual$/, "")),
        ),
      ),
    ),
  );
  const heads = ["Keywords", "Meaning", "Merged", "Reranked"].map((name) => el("span", {}, name));
  $("route-grid").replaceChildren(
    el("div", { class: "route-heads", "aria-hidden": "true" }, ...heads),
    el("span"),
    chart,
    labels,
  );
}
