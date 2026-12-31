import { $, el } from "./dom.js";

// Turns [2] into a link to source 2. The prefix keeps ids unique on the page.
export function withCitations(text, prefix) {
  return text.split(/(\[\d+\])/).map((part) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return part;
    return el(
      "a",
      {
        class: "cite",
        href: `#${prefix}-${match[1]}`,
        "aria-label": `Source ${match[1]}`,
        onclick: () => ($(`${prefix}-${match[1]}`).open = true),
      },
      match[1],
    );
  });
}

export function sourceList(sources, prefix, openFirst = false) {
  if (!sources.some(Boolean)) return [];
  return [
    el("h3", {}, "Sources"),
    ...sources.map((source, index) => {
      if (!source) return null; // keeps the numbers of the others
      const open = openFirst && index === 0;
      return el(
        "details",
        { id: `${prefix}-${index + 1}`, open },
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
