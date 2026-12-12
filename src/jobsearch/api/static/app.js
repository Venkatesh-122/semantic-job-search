// Search page. Calls GET /search and GET /health on the same origin; no build step.
// Job text comes from third-party feeds, so it is only ever written with textContent.

const $ = (id) => document.getElementById(id);
const form = $("search");
const list = $("list");
const statusLine = $("status");
const moreButton = $("more");
const rail = $("rail");

const PAGE_SIZES = [10, 25, 50]; // 50 is the API's maximum
let pageSize = PAGE_SIZES[0];
let inFlight = null;

// --- Form <-> URL ----------------------------------------------------------------------

/** Non-empty fields, minus defaults, so shared links stay short. */
function readForm() {
  const state = new URLSearchParams();
  for (const [name, value] of new FormData(form)) {
    const trimmed = value.trim();
    if (trimmed) state.set(name, trimmed);
  }
  if (state.get("mode") === "hybrid") state.delete("mode");
  if (!state.has("salary_min")) state.delete("currency");
  if ($("personalize").checked) state.delete("personalize");
  else state.set("personalize", "false");
  return state;
}

/** "Outside my experience" means nothing until the years are filled in. */
function syncFitOnly() {
  $("fit_only").disabled = !$("years_experience").value;
}

function fillForm(state) {
  form.reset();
  for (const [name, value] of state) {
    if (name === "fit_only") $("fit_only").checked = value === "1";
    else if (name === "personalize") $("personalize").checked = value !== "false";
    else if (name in form.elements) form.elements[name].value = value;
  }
  syncFitOnly();
}

/** The page's state, translated to the API's parameters. */
function toApiParams(state) {
  const params = new URLSearchParams(state);
  params.delete("fit_only");
  if (state.has("fit_only")) {
    params.set("experience_min", state.get("years_experience"));
    params.set("experience_max", state.get("years_experience"));
  }
  params.set("limit", pageSize);
  return params;
}

// --- Formatting ------------------------------------------------------------------------

const WORK_MODES = { onsite: "On-site", hybrid: "Hybrid", remote: "Remote" };

// Names that capitalizing the first letter gets wrong.
const SKILL_NAMES = {
  javascript: "JavaScript", typescript: "TypeScript", sql: "SQL", postgresql: "PostgreSQL",
  mysql: "MySQL", mongodb: "MongoDB", dbt: "dbt", bigquery: "BigQuery", aws: "AWS", gcp: "GCP",
  "ci/cd": "CI/CD", html: "HTML", css: "CSS", "node.js": "Node.js", fastapi: "FastAPI",
  graphql: "GraphQL", "rest api": "REST API", nlp: "NLP", llm: "LLM", pytorch: "PyTorch",
  tensorflow: "TensorFlow", "a/b testing": "A/B testing", "power bi": "Power BI", ios: "iOS",
  "spring boot": "Spring Boot",
};
const skillName = (s) => SKILL_NAMES[s] ?? s.charAt(0).toUpperCase() + s.slice(1);

const plural = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;

function salaryText(job) {
  const { salary_min: low, salary_max: high, currency } = job;
  if (low == null && high == null) return null;
  const inr = currency === "INR";
  const scale = inr ? 100_000 : 1_000;
  const number = (v) => (v / scale).toLocaleString("en-IN", { maximumFractionDigits: inr ? 1 : 0 });
  const range = low == null ? `up to ${number(high)}`
    : high == null ? `from ${number(low)}`
    : number(low) === number(high) ? number(low)
    : `${number(low)}–${number(high)}`;
  if (inr) return `₹${range} lakh`;
  return currency === "USD" ? `$${range}k` : `${range}k ${currency ?? ""}`.trim();
}

function experienceText(job) {
  const { experience_min: low, experience_max: high } = job;
  if (low == null && high == null) return null;
  if (high == null) return `${low}+ years`;
  if (low == null) return `up to ${plural(high, "year")}`;
  return low === high ? plural(low, "year") : `${low}–${high} years`;
}

function postedText(job) {
  const days = Math.max(0, Math.floor((Date.now() - new Date(job.posted_at)) / 86_400_000));
  return days === 0 ? "today" : days === 1 ? "yesterday" : `${days} days ago`;
}

// --- Rendering -------------------------------------------------------------------------

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function foundBy(scores) {
  const { keyword_rank: words, vector_rank: meaning } = scores;
  if (words && meaning) return `#${words} by words, #${meaning} by meaning`;
  if (words) return `#${words} by words`;
  return meaning ? `#${meaning} by meaning` : "";
}

/** [label, value 0-1 or null when the profile says nothing about it, note] */
function signalRows(job, state) {
  const s = job.scores;
  const rows = [["Relevance", s.relevance, "compared with the best match"]];
  if (state.get("personalize") === "false") return rows;
  rows.push(
    state.has("skills")
      ? ["Skills", s.skills, `you have ${job.matched_skills.length} of ${job.skills.length}`]
      : ["Skills", null, "add your skills to use this"],
    state.has("preferred_locations")
      ? ["Location", s.location, s.location === 1 ? "a city you prefer"
          : s.location > 0 ? "remote, so it works from your city" : "not a city you prefer"]
      : ["Location", null, "add cities to use this"],
    ["How new", s.recency, `posted ${postedText(job)}`],
    state.has("years_experience")
      ? ["Experience", s.experience, `you have ${plural(Number(state.get("years_experience")), "year")}, they ask for ${experienceText(job) ?? "any"}`]
      : ["Experience", null, "add your years to use this"],
  );
  return rows;
}

function renderSignal([label, value, note]) {
  const row = element("div");
  const bar = element("span", null, "bar");
  if (value != null) {
    const fill = element("i");
    fill.style.width = `${Math.round(value * 100)}%`;
    bar.append(fill);
  }
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", value == null ? "not used" : `${Math.round(value * 100)} out of 100`);
  const measure = element("dd");
  measure.append(bar);
  row.append(element("dt", label), measure, element("dd", note, "note"));
  return row;
}

function renderJob(job, index, state) {
  const node = $("job-template").content.cloneNode(true);
  node.querySelector(".rank").textContent = index + 1;
  node.querySelector("h2").textContent = job.title;

  const facts = node.querySelector(".facts");
  facts.append(element("strong", job.company));
  const place = job.work_mode === "remote" && /^remote/i.test(job.location)
    ? [job.location]
    : [job.location, WORK_MODES[job.work_mode] ?? job.work_mode];
  const rest = [...place, experienceText(job), salaryText(job), `posted ${postedText(job)}`];
  facts.append(`, ${rest.filter(Boolean).join(", ")}`);

  const skills = node.querySelector(".skills");
  const matched = new Set(job.matched_skills);
  const ordered = [...job.skills].sort((a, b) => matched.has(b) - matched.has(a));
  skills.append(...ordered.map((s) => element("li", skillName(s), matched.has(s) ? "matched" : "")));
  skills.hidden = ordered.length === 0;

  node.querySelector(".why").open = index === 0; // show once how the explanation looks
  node.querySelector(".why-found").textContent = foundBy(job.scores);
  node.querySelector(".signals").append(...signalRows(job, state).map(renderSignal));

  if (job.matched_passage) {
    node.querySelector(".passage").hidden = false;
    node.querySelector(".passage p").textContent = job.matched_passage;
  }
  return node;
}

function showStatus(text, isError = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("error", isError);
}

function render(body, state) {
  list.replaceChildren(...body.results.map((job, i) => renderJob(job, i, state)));
  if (body.count === 0) {
    const filtered = ["location", "work_mode", "salary_min", "fit_only"].some((f) => state.has(f));
    showStatus(filtered
      ? "No jobs match these filters. Remove a filter and search again."
      : "No jobs found. Try other words, or match by meaning.");
  } else {
    showStatus(`${plural(body.count, "job")}, best first. Searched in ${Math.round(body.took_ms)} ms.`);
  }
  moreButton.hidden = body.count < pageSize || pageSize === PAGE_SIZES.at(-1);
}

// --- Searching -------------------------------------------------------------------------

async function errorText(response) {
  if (response.status === 422) {
    const detail = (await response.json().catch(() => ({}))).detail;
    const reason = Array.isArray(detail) ? detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ") : detail;
    return `The search wasn't accepted. ${reason ?? "Check the filters."}`;
  }
  return "The search failed on the server. The database may be waking up, so try again in a few seconds.";
}

async function search(state) {
  inFlight?.abort();
  const request = (inFlight = new AbortController());
  $("intro").hidden = true;
  list.setAttribute("aria-busy", "true");
  showStatus("Searching…");
  try {
    const response = await fetch(`/search?${toApiParams(state)}`, { signal: request.signal });
    if (!response.ok) throw new Error(await errorText(response));
    render(await response.json(), state);
  } catch (error) {
    if (request.signal.aborted) return; // a newer search replaced this one
    list.replaceChildren();
    moreButton.hidden = true;
    showStatus(error instanceof TypeError
      ? "Can't reach the server. Check your connection and try again."
      : error.message, true);
  } finally {
    if (inFlight === request) list.removeAttribute("aria-busy");
  }
}

function startSearch({ remember = true } = {}) {
  const state = readForm();
  pageSize = PAGE_SIZES[0];
  if (remember) history.pushState(null, "", `?${state}`);
  document.title = `${state.get("q")} | Semantic Job Search`;
  if (narrow.matches) rail.open = false;
  return search(state);
}

function showIntro() {
  inFlight?.abort();
  list.replaceChildren();
  list.removeAttribute("aria-busy");
  moreButton.hidden = true;
  showStatus("");
  $("intro").hidden = false;
  document.title = "Semantic Job Search";
}

function loadFromUrl() {
  const state = new URLSearchParams(location.search);
  fillForm(state);
  if (state.get("q")?.trim()) startSearch({ remember: false });
  else showIntro();
}

// --- Wiring ----------------------------------------------------------------------------

const narrow = matchMedia("(max-width: 800px)");
const syncRail = () => { rail.open = !narrow.matches; };
narrow.addEventListener("change", syncRail);
syncRail();

form.addEventListener("submit", (event) => {
  event.preventDefault();
  startSearch();
});

form.addEventListener("input", syncFitOnly);

// A field the browser rejects may sit inside the collapsed rail, where it can't show its message.
form.addEventListener("invalid", () => { rail.open = true; }, true);

form.addEventListener("change", (event) => {
  // Choices apply at once; typed fields wait for Enter or Apply.
  if (event.target.matches("[type=radio], [type=checkbox], select") && $("q").value.trim()) {
    if (form.reportValidity()) startSearch();
  }
});

$("clear").addEventListener("click", () => {
  const query = $("q").value;
  fillForm(new URLSearchParams({ q: query }));
  if (query.trim()) startSearch();
});

moreButton.addEventListener("click", () => {
  pageSize = PAGE_SIZES[PAGE_SIZES.indexOf(pageSize) + 1];
  search(readForm());
});

for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    fillForm(new URLSearchParams(button.dataset.example));
    startSearch();
  });
}

addEventListener("popstate", loadFromUrl);

fetch("/health")
  .then((response) => response.json())
  .then((health) => {
    $("index-facts").textContent = health.status === "ok"
      ? `${health.active_jobs.toLocaleString("en-IN")} jobs indexed with ${health.model.split("/").at(-1)} and pgvector ${health.pgvector}.`
      : "The job database can't be reached right now.";
  })
  .catch(() => {});

loadFromUrl();
