"use strict";
// Gemini analysis panel - shared by the app (index.html) and the 3D walkthrough viewer (walkthrough.html).
// renderAnalysis(el, analysis, {issueHref, onRegenerate}) paints a tabbed card body into `el`.
(function () {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const URG = { urgent: "Urgent", soon: "Soon", plan: "Plan", monitor: "Monitor", verify_first: "Verify first" };
  const WHO = { owner: "Owner", contractor: "Contractor", specialist: "Specialist", surveyor: "Surveyor", underwriter: "Underwriter" };
  const shortId = (id) => "#" + String(id).split("-").pop();

  function when(iso) {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  }

  function tabsHtml(a) {
    const nF = (a.findings_analysis || []).length, nA = (a.action_plan || []).length;
    const t = [["summary", "Summary"], ["findings", `Findings${nF ? ` <span class="an-n">${nF}</span>` : ""}`],
      ["plan", `Action plan${nA ? ` <span class="an-n">${nA}</span>` : ""}`], ["views", "Insurance & lending"], ["visit", "Site visit"]];
    return `<div class="an-tabs" role="tablist">${t.map(([k, l], i) =>
      `<button type="button" role="tab" data-t="${k}" class="${i ? "" : "on"}" aria-selected="${!i}">${l}</button>`).join("")}</div>`;
  }

  function body(a, o) {
    const link = (id) => o.issueHref ? `<a href="${esc(o.issueHref(id))}">${esc(shortId(id))}</a>` : esc(shortId(id));
    const fa = (a.findings_analysis || []).map((f) => `<article class="an-f">
        <div class="an-f-top"><b>${link(f.issue_id)} ${esc(f.title)}</b>
          <span class="an-urg ${esc(f.urgency)}">${esc(URG[f.urgency] || f.urgency || "")}</span></div>
        <p>${esc(f.what_we_see)}</p>
        ${(f.possible_causes || []).length ? `<p class="an-k"><span>Possible causes</span>${f.possible_causes.map(esc).join(" · ")}</p>` : ""}
        ${f.if_ignored ? `<p class="an-k"><span>If ignored</span>${esc(f.if_ignored)}</p>` : ""}
        <p class="an-k an-do"><span>Do</span>${esc(f.recommended_action)} <em>${esc(WHO[f.who] || f.who || "")}</em></p></article>`).join("")
      || `<p class="an-empty">No findings to analyse — no visible defects were confirmed.</p>`;
    const plan = (a.action_plan || []).map((x) => `<li><span class="an-pri">${esc(x.priority)}</span>
        <div><b>${esc(x.action)}</b><small>${esc(WHO[x.who] || x.who || "")} · ${esc(x.timeframe || "")}</small></div></li>`).join("");
    const view = (h, t) => t ? `<div class="an-view"><h4>${h}</h4><p>${esc(t)}</p></div>` : "";
    return `
      <div class="an-pane" data-p="summary">
        ${a.headline ? `<p class="an-head">${esc(a.headline)}</p>` : ""}
        <p>${esc(a.executive_summary)}</p>
        ${a.condition_overview ? `<h4>Condition</h4><p>${esc(a.condition_overview)}</p>` : ""}
      </div>
      <div class="an-pane" data-p="findings" hidden>${fa}</div>
      <div class="an-pane" data-p="plan" hidden>${plan ? `<ol class="an-plan">${plan}</ol>` : `<p class="an-empty">No actions.</p>`}</div>
      <div class="an-pane" data-p="views" hidden>${view("Insurance", a.insurance_view)}${view("Lending &amp; valuation", a.lending_valuation_view)}${view("Evidence quality", a.evidence_quality)}</div>
      <div class="an-pane" data-p="visit" hidden>
        ${(a.site_visit_questions || []).length ? `<h4>Questions for the site visit</h4><ul>${a.site_visit_questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ul>` : ""}
        ${(a.limitations || []).length ? `<h4>Limitations</h4><ul>${a.limitations.map((q) => `<li>${esc(q)}</li>`).join("")}</ul>` : ""}
      </div>`;
  }

  window.renderAnalysis = function (el, a, o = {}) {
    if (!a) {
      el.innerHTML = `<div class="an-none"><p>${esc(o.emptyText || "No Gemini analysis yet.")}</p>
        ${o.onRegenerate ? `<button type="button" class="an-gen">Generate analysis</button>` : ""}</div>`;
    } else {
      el.innerHTML = tabsHtml(a) + `<div class="an-body">${body(a, o)}</div>
        <div class="an-foot"><span>Written by ${esc(a.model || "Gemini")}${a.generated_at ? " · " + esc(when(a.generated_at)) : ""} ·
          explains, but does not change, the rule-engine results</span>
          ${o.onRegenerate ? `<button type="button" class="an-gen ghost">Regenerate</button>` : ""}</div>`;
      el.querySelectorAll(".an-tabs button").forEach((b) => b.onclick = () => {
        el.querySelectorAll(".an-tabs button").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-selected", x === b); });
        el.querySelectorAll(".an-pane").forEach((p) => { p.hidden = p.dataset.p !== b.dataset.t; });
      });
    }
    const g = el.querySelector(".an-gen");
    if (g && o.onRegenerate) g.onclick = async () => {
      g.disabled = true; g.classList.add("busy"); g.textContent = "Gemini is writing…";
      try { await o.onRegenerate(); }
      catch (e) { g.disabled = false; g.classList.remove("busy"); g.textContent = "Try again";
        let m = el.querySelector(".an-err"); if (!m) { m = document.createElement("p"); m.className = "an-err"; el.appendChild(m); }
        m.textContent = e.message || String(e); }
    };
  };
})();
