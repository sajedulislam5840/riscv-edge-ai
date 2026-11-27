// Calm motion layer for both pages: scroll progress, a hairline under the sticky bar, reveal on scroll,
// and count-up for the headline numbers. Everything here is cosmetic: with JavaScript off, or with
// "reduce motion" set, the page shows its final state at once. No numbers are typed here; the
// count-up animates whatever text landing.js / app.js already wrote into the element.
(function () {
  "use strict";
  const root = document.documentElement;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---- scroll progress bar and the line under the top bar
  const bar = document.createElement("div");
  bar.className = "progress";
  bar.setAttribute("aria-hidden", "true");
  document.body.appendChild(bar);
  const top = document.querySelector(".topbar");
  let ticking = false;
  function onScroll() {
    ticking = false;
    const max = root.scrollHeight - window.innerHeight;
    bar.style.transform = "scaleX(" + (max > 0 ? Math.min(1, window.scrollY / max) : 0) + ")";
    if (top) top.classList.toggle("is-stuck", window.scrollY > 8);
  }
  window.addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
  onScroll();

  if (calm || !("IntersectionObserver" in window)) { root.classList.add("calm"); return; }

  // ---- reveal on scroll, staggered inside each group
  function mark(selector, step) {
    document.querySelectorAll(selector).forEach((el, i) => {
      el.classList.add("reveal");
      el.style.setProperty("--d", (Math.min(i, 8) * (step || 0.08)).toFixed(2) + "s");
    });
  }
  mark(".cover-text > *", 0.09);
  mark(".lanes", 0);
  document.querySelector(".lanes")?.style.setProperty("--d", "0.35s");
  mark(".keys li", 0.09);
  mark(".keys-note", 0);
  mark(".stage", 0.12);
  mark(".proof-item", 0.1);
  mark("main > section > :is(h2, h3, p, .sec-head, .tr-lane, .tr-controls, .proof-sub, table, .facts, .steps, .precision-grid, .riscv-grid, .demo-grid, .datapath-scroll, .speed)", 0.06);
  const stages = document.querySelector(".stages");
  if (stages) stages.classList.add("draw");

  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      e.target.classList.add("is-in");
      io.unobserve(e.target);
    });
  }, { rootMargin: "0px 0px -8% 0px", threshold: 0 });
  document.querySelectorAll(".reveal, .stages.draw").forEach((el) => io.observe(el));

  // ---- count-up for headline numbers (leaf elements only, so nested data-r spans stay intact)
  const counters = [...document.querySelectorAll(".keys b, .proof-big, #key-cycles, #key-time")]
    .filter((el, i, all) => all.indexOf(el) === i && el.children.length === 0);
  const out = (n, dec, group) => (group ? n.toLocaleString("en", { minimumFractionDigits: dec, maximumFractionDigits: dec }) : n.toFixed(dec));
  const cio = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      cio.unobserve(e.target);
      const el = e.target, text = el.dataset.final;
      const m = /^([\d,]*\.?\d+)(.*)$/.exec(text);
      if (!m) return;
      const dec = (m[1].split(".")[1] || "").length, group = m[1].includes(","), end = parseFloat(m[1].replace(/,/g, ""));
      const t0 = performance.now(), dur = 1200;
      (function step(now) {
        const p = Math.min(1, (now - t0) / dur), k = 1 - Math.pow(1 - p, 3);
        el.textContent = p < 1 ? out(end * k, dec, group) + m[2] : text;
        if (p < 1) requestAnimationFrame(step);
      })(t0);
    });
  }, { threshold: 0.7 });
  counters.forEach((el) => {
    el.dataset.final = el.textContent.trim();
    cio.observe(el);
  });
})();
