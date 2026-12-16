// Animated tile view for one board element. Static cells underneath; tiles
// are absolutely-positioned nodes placed via --r/--c CSS vars (transform
// transitions animate slides). After applying a step's moves, settle()
// reconciles nodes against the authoritative post board, so the view is
// idempotent — interrupted transitions can never stack ghosts.

const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const FADE_MS = 160;

// [background, foreground] per tile value; shared with the share poster.
const TILES = {
  2: ['#24304d', '#c9d3f5'], 4: ['#2c3c66', '#dbe3ff'], 8: ['#3157a8', '#ffffff'],
  16: ['#2f7de0', '#ffffff'], 32: ['#1ea5d6', '#ffffff'], 64: ['#13bfae', '#03201c'],
  128: ['#3fd48a', '#062214'], 256: ['#a3d93a', '#1c2604'], 512: ['#f2c230', '#2a1f00'],
  1024: ['#ff9a3c', '#2a1200'], 2048: ['#ff5d73', '#ffffff'], 4096: ['#c64bff', '#ffffff'],
  8192: ['#7d5cff', '#ffffff'],
};
export const tileColors = (v) => TILES[v] ?? ['#ffffff', '#111111'];

function paint(el, v) {
  const [bg, fg] = tileColors(v);
  el.textContent = v;
  el.dataset.len = String(v).length;
  el.style.background = bg;
  el.style.color = fg;
  el.style.boxShadow = v >= 128 ? `0 0 ${v >= 2048 ? 26 : 14}px ${bg}80` : '';
}

const place = (el, cell) => {
  el.style.setProperty('--r', cell >> 2);
  el.style.setProperty('--c', cell & 3);
};

export function createBoardView(boardEl) {
  boardEl.insertAdjacentHTML('afterbegin',
    `<div class="cells">${'<i></i>'.repeat(16)}</div><div class="tiles"></div>`);
  const layer = boardEl.querySelector('.tiles');
  let nodes = [];
  let shown = null;
  let ptr = 0;

  const add = (v, cell, cls = '') => {
    const el = document.createElement('div');
    el.className = `tile ${cls}`;
    place(el, cell);
    paint(el, v);
    layer.appendChild(el);
    nodes.push({ el, cell, value: v });
  };

  // Untrack immediately (later events can't touch it), fade the element.
  const kill = (node) => {
    nodes.splice(nodes.indexOf(node), 1);
    node.el.classList.add('gone');
    if (REDUCED) node.el.remove();
    else setTimeout(() => node.el.remove(), FADE_MS);
  };

  const rebuild = (board) => {
    layer.textContent = '';
    nodes = [];
    board.forEach((v, i) => v && add(v, i));
  };

  // Merged twins and nodes on empty cells die; survivors take true values.
  const settle = (board) => {
    const seen = new Set();
    for (const n of nodes.slice()) {
      if (seen.has(n.cell) || !board[n.cell]) kill(n);
      else seen.add(n.cell);
    }
    for (const n of nodes) {
      if (n.value === board[n.cell]) continue;
      n.value = board[n.cell];
      paint(n.el, n.value);
      if (!REDUCED) n.el.animate([{ scale: 1 }, { scale: 1.16 }, { scale: 1 }],
        { duration: 170, delay: 80, easing: 'ease-out' });
    }
  };

  /** Sync to `board` (flat 16), animating `events` appended since last call. */
  function render(board, events, instant = false) {
    if (shown && board.every((v, i) => v === shown[i])) return;
    const fresh = events.slice(ptr);
    if (instant || fresh.length === 0) rebuild(board); // restart / fast-forward
    else {
      for (const ev of fresh) {
        for (const m of ev.moves) {
          const n = nodes.find((x) => x.cell === m.from);
          if (n) { place(n.el, m.to); n.cell = m.to; }
        }
        if (ev.spawn !== null) add(board[ev.spawn], ev.spawn, 'spawn');
      }
      settle(board);
    }
    shown = board.slice();
    ptr = events.length;
  }

  return { render };
}
