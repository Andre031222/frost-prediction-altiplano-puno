/* ============================================================
   FROST PREDICTION ALTIPLANO — Main JS
   ============================================================ */
'use strict';

/* ── Active nav links (top + bottom) ── */
(function () {
  const path = window.location.pathname;
  document.querySelectorAll('.nav-link, .bottom-nav-item').forEach(l => {
    const href = l.getAttribute('href');
    if (href === path || (href !== '/' && path.startsWith(href))) {
      l.classList.add('active');
    }
  });
})();

/* ── Navbar shadow on scroll ── */
(function () {
  const nav = document.querySelector('.navbar');
  if (!nav) return;
  const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 10);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
})();

/* ── Scroll reveal ── */
(function () {
  const els = document.querySelectorAll('.reveal');
  if (!els.length) return;
  const io = new IntersectionObserver(entries => {
    entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); } });
  }, { threshold: 0.12 });
  els.forEach(el => io.observe(el));
})();

/* ── Animated counter for hero metrics ── */
window.animateCounter = function (el, target, decimals, suffix, duration) {
  suffix   = suffix   || '';
  duration = duration || 1200;
  decimals = decimals || 0;
  const start = performance.now();
  function step(now) {
    const p = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - p, 3);  // ease-out cubic
    const val = (target * ease).toFixed(decimals);
    el.textContent = val + suffix;
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
};

/* ── Shared Plotly config ── */
window.PL = {
  layout: {
    paper_bgcolor: 'transparent',
    plot_bgcolor: '#f7f8fa',
    font: {
      family: "system-ui, -apple-system, 'Segoe UI', sans-serif",
      size: 12,
      color: '#64748b'
    },
    hoverlabel: { bgcolor: '#0f2444', font: { color: 'white', size: 12 }, bordercolor: '#0f2444' },
    colorway: ['#0f2444','#1d4ed8','#15803d','#7c3aed','#c2410c','#0891b2','#b45309','#64748b'],
    legend: { bgcolor: 'transparent', bordercolor: 'transparent' }
  },
  cfg: { responsive: true, displayModeBar: false }
};

window.plot = function (id, traces, layout, cfg) {
  const el = document.getElementById(id);
  if (!el) return;
  const L = Object.assign({}, window.PL.layout, layout || {});
  const C = Object.assign({}, window.PL.cfg, cfg || {});
  Plotly.newPlot(el, traces, L, C);
  new ResizeObserver(() => Plotly.relayout(el, {})).observe(el);
};

/* ── Number helpers ── */
window.fix = (v, d = 2) => typeof v === 'number' ? v.toFixed(d) : String(v);

/* ── Temperature CSS class ── */
window.tempClass = function (t) {
  if (t > 0)   return 'frost-none';
  if (t > -3)  return 'frost-light';
  if (t > -7)  return 'frost-moderate';
  return 'frost-severe';
};

/* ── API fetch (con mensaje de error detallado) ── */
window.api = async function (url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = 'HTTP ' + r.status;
    try { const j = await r.json(); msg = j.error || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
};

/* ── Debounce util ── */
window.debounce = function (fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
};
