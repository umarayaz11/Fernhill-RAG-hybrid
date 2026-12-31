import { $, el } from "./dom.js";
import { sourceList, withCitations } from "./sources.js";

const HISTORY = 11; // the API accepts 12 messages at most
const REASONS = {
  changed_mind: "Changed my mind",
  faulty: "It is faulty",
  damaged: "It arrived damaged",
  wrong_item: "Wrong item received",
};

const history = [];
let count = 0;

$("samples").addEventListener("click", (event) => {
  if (event.target.tagName !== "BUTTON") return;
  $("message").value = event.target.textContent;
  $("form").requestSubmit();
});

$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

async function post(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The server did not respond. Check your connection and send it again.");
  }
  const data = await response.json().catch(() => null);
  if (response.ok && data) return data;
  if (typeof data?.detail === "string") throw new Error(data.detail);
  throw new Error("The server returned an error. Try again in a minute.");
}

function add(...nodes) {
  $("log").append(...nodes);
  nodes.at(-1).scrollIntoView({ block: "nearest" });
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text || $("send").disabled) return;
  $("send").disabled = true;
  $("send").textContent = "Checking";
  $("message").value = "";
  add(el("div", { class: "from-customer" }, text));
  const messages = [...history.slice(-HISTORY), { role: "user", content: text }];
  try {
    const data = await post("/api/chat", { messages });
    // A failed message is not kept, so sending it again starts clean.
    history.push(messages.at(-1), { role: "assistant", content: data.answer });
    add(answer(data));
  } catch (error) {
    add(el("div", { class: "from-shop" }, el("p", { class: "notice" }, error.message)));
    $("message").value = text;
  } finally {
    $("send").disabled = false;
    $("send").textContent = "Send";
  }
});

function answer(data) {
  const prefix = `answer-${++count}`;
  // Show the sources the answer cites. If it cites none, show them only without a model.
  const used = data.notice
    ? data.sources
    : data.sources.map((source, index) => (data.cited.includes(index + 1) ? source : null));
  const list = sourceList(used, prefix, Boolean(data.notice));
  return el(
    "div",
    { class: "from-shop" },
    data.steps.length
      ? el(
          "ul",
          { class: "steps" },
          ...data.steps.map((step) =>
            el("li", { class: step.ok ? null : "failed" }, step.ok ? step.label : `${step.label}, not found or not allowed`),
          ),
        )
      : null,
    el("p", { class: "text" }, ...withCitations(data.answer, prefix)),
    data.notice ? el("p", { class: "notice" }, data.notice) : null,
    list.length ? el("div", { class: "sources" }, ...list) : null,
    data.action ? confirmCard(data.action) : null,
  );
}

function confirmCard(action) {
  const rows = [
    ["Order", action.order_id],
    ["Item", action.product_name],
    ["Reason", REASONS[action.reason] ?? action.reason],
    ["Return cost", action.return_cost],
    ["Expected refund", action.expected_refund],
  ];
  const finish = (message) => {
    card.querySelectorAll("button").forEach((button) => (button.disabled = true));
    history.push({ role: "assistant", content: message });
    add(el("div", { class: "from-shop" }, el("p", { class: "text" }, message)));
  };
  const card = el(
    "div",
    { class: "confirm", role: "group", "aria-label": "Confirm the return request" },
    el("dl", {}, ...rows.flatMap(([name, value]) => [el("dt", {}, name), el("dd", {}, value)])),
    el(
      "button",
      {
        type: "button",
        onclick: async (event) => {
          event.target.disabled = true;
          try {
            finish((await post("/api/confirm", { id: action.id })).message);
          } catch (error) {
            finish(error.message);
          }
        },
      },
      "Send return request",
    ),
    el(
      "button",
      { type: "button", class: "quiet", onclick: () => finish("The return request was not sent.") },
      "Don't send",
    ),
  );
  return card;
}
