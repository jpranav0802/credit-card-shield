"use strict";

const $ = (id) => document.getElementById(id);
const dollars = (value) => Number(value).toLocaleString("en-CA", { style: "currency", currency: "USD", currencyDisplay: "narrowSymbol" });
let queue = [];
let waiting = 0;
let wrongBlock = 0;
let openId = null;

// Text always goes in as text, never as HTML, because some of it comes from the buyer.
function make(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function fillList(id, rows) {
  $(id).replaceChildren(...rows.map(([name, value]) => {
    const row = make("div");
    row.append(make("dt", name), make("dd", value));
    return row;
  }));
}

function howLong(hours) {
  if (hours === null) return "Never used before";
  if (hours < 1) return `${Math.round(hours * 60)} min ago`;
  if (hours < 48) return `${Math.round(hours)} hours ago`;
  return `${Math.round(hours / 24)} days ago`;
}

function show(payment) {
  $("payment").hidden = !payment;
  $("empty").hidden = Boolean(payment);
  if (!payment) return;
  $("amount").textContent = dollars(payment.amount);
  const risk = Math.round(payment.risk * 100);
  $("risk-text").textContent = `${risk}% chance of fraud`;
  $("marker").style.width = `${risk}%`;
  $("stakes").textContent =
    `If you approve it and it's fraud, the bank loses ${dollars(payment.amount)}. ` +
    `If you block it and the customer is honest, that costs about $${wrongBlock}.`;
  $("reasons").replaceChildren(...payment.reasons.map((reason) => make("li", reason[0].toUpperCase() + reason.slice(1))));
  const past = payment.card_history;
  fillList("history", past ? [
    ["Last payment", howLong(past.hours_since_last)],
    ["In the last hour", `${past.payments_last_hour} (${dollars(past.spent_last_hour)})`],
    ["In the last day", `${past.payments_last_day} (${dollars(past.spent_last_day)})`],
    ["Payments in total", past.payments_before],
    ["Compared with usual", past.times_usual_amount === null ? "-" : `${past.times_usual_amount.toFixed(1)} times`],
  ] : [["Card history", "Not available"]]);
  fillList("details", Object.entries(payment.details));
}

function draw() {
  if (!queue.some((payment) => payment.id === openId)) openId = queue[0]?.id ?? null;
  const shown = waiting > queue.length ? `, showing the ${queue.length} with most money at risk` : "";
  $("count").textContent = `${waiting} waiting${shown}`;
  $("queue").replaceChildren(...queue.map((payment) => {
    const button = make("button");
    button.type = "button";
    button.append(make("span", dollars(payment.amount)), make("span", `${Math.round(payment.risk * 100)}% risk`));
    if (payment.id === openId) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => { openId = payment.id; $("note").textContent = ""; draw(); });
    const item = make("li");
    item.append(button);
    return item;
  }));
  show(queue.find((payment) => payment.id === openId));
}

async function refresh() {
  try {
    const reply = await fetch("/reviews");
    if (!reply.ok) throw new Error(reply.status);
    const fresh = await reply.json();
    ({ payments: queue, waiting, wrong_block: wrongBlock } = fresh);
    draw();
  } catch {
    $("count").textContent = "Can't reach the service. Is it running?";
  }
}

async function decide(decision) {
  const payment = queue.find((item) => item.id === openId);
  $("approve").disabled = $("block").disabled = true;
  try {
    const reply = await fetch(`/reviews/${payment.id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    });
    if (!reply.ok) throw new Error(reply.status);
    queue = queue.filter((item) => item.id !== payment.id);
    waiting -= 1;
    draw();
    $("note").textContent = `${decision === "approve" ? "Approved" : "Blocked"} ${dollars(payment.amount)}`;
  } catch {
    $("note").textContent = "That wasn't saved. Try again.";
  }
  $("approve").disabled = $("block").disabled = false;
}

$("approve").addEventListener("click", () => decide("approve"));
$("block").addEventListener("click", () => decide("block"));
refresh();
setInterval(refresh, 3000);
