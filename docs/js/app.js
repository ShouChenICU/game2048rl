// Page layer: wires the DOM-free race (game.js) to board views, input
// (keys + swipe), the AI tick timer / fast-forward, and the result sheet.
import { loadModel, forward } from './model.js';
import { createRace } from './game.js';
import { createBoardView } from './board.js';
import {
  fmt, parseChallenge, challengeUrl, shareText, drawPoster, posterFile, canShareFile, shareFile, copyText,
} from './share.js';

const $ = (id) => document.getElementById(id);
const KEYS = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3, w: 0, d: 1, s: 2, a: 3 };
// Rubber-band pacing: AI delay = base × (aiScore / humanScore)^PACE_EXP, clamped, so it
// slows while ahead and catches up while behind; SMOOTH damps early swings.
const AI_BASE_MS = 200; // ~5 moves/s at parity, and after the human ends
const AI_MIN_MS = 60;
const AI_MAX_MS = 1000;
const PACE_SMOOTH = 128;
const PACE_EXP = 3;
const FAST_BUDGET_MS = 12; // AI ticks per frame while fast-forwarding, as a time budget
const SWIPE_PX = 24;
const BEST_KEY = 'g2048rl.best';
const BASE_URL = location.origin + location.pathname;

const store = {
  get: () => { try { return Number(localStorage.getItem(BEST_KEY)) || 0; } catch { return 0; } },
  set: (v) => { try { localStorage.setItem(BEST_KEY, v); } catch { /* private mode */ } },
};
const challenge = parseChallenge(location.search);

function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toast.t);
  toast.t = setTimeout(() => el.classList.remove('show'), 2200);
}

function intro() {
  const best = store.get();
  if (best) { $('best').hidden = false; $('best').textContent = `你的最佳成绩：${fmt(best)} 分`; }
  if (!challenge) return;
  $('challenge').hidden = false;
  $('challenge').innerHTML = `好友拿了 <b>${fmt(challenge.score)}</b> 分（最大块 ${challenge.maxTile}）向你发起挑战`;
  $('target').hidden = false;
}

function boot(model) {
  const race = createRace({ model });
  const views = { left: createBoardView($('human-board')), right: createBoardView($('ai-board')) };
  let fast = false;
  let result = null; // last finished race, for the share sheet
  let file = null;

  const aiDelay = ({ left, right }) => (left.terminal ? AI_BASE_MS : Math.min(AI_MAX_MS, Math.max(AI_MIN_MS,
    AI_BASE_MS * ((right.score + PACE_SMOOTH) / (left.score + PACE_SMOOTH)) ** PACE_EXP)));
  const rate = (s) => {
    const r = 1000 / aiDelay(s);
    return r < 2 ? +r.toFixed(1) : Math.round(r);
  };

  const status = (s) => {
    const { left, right, phase } = s;
    return phase === 'idle' ? '等待开局'
      : phase === 'done' ? '本局结束'
        : right.terminal ? 'AI 已终局，轮到你追分'
          : left.terminal ? (fast ? 'AI 快进中…' : '你已终局，AI 还在继续')
            : `AI 对弈中 · 约 ${rate(s)} 步/秒`;
  };

  function render(instant = false) {
    const s = race.state;
    const { left, right } = s;
    views.left.render(left.board, race.left.lastEvents);
    views.right.render(right.board, race.right.lastEvents, instant);
    $('hs').textContent = fmt(left.score);
    $('as').textContent = fmt(right.score);
    $('hsub').textContent = `最大块 ${left.maxTile} · ${race.left.lastEvents.length} 步`;
    $('asub').textContent = `最大块 ${right.maxTile} · ${race.right.lastEvents.length} 步`;
    const total = left.score + right.score;
    $('tug').style.width = `${total ? (left.score / total) * 100 : 50}%`;
    $('human-side').classList.toggle('ended', left.terminal);
    $('ai-side').classList.toggle('ended', right.terminal);
    $('ai-status').textContent = status(s);
    $('ff').hidden = !(s.phase === 'running' && left.terminal && !right.terminal && !fast);
    $('restart').hidden = s.phase === 'idle';
    if (challenge) {
      const beat = left.score > challenge.score;
      $('target').textContent = beat ? `已超越好友 ${fmt(challenge.score)}` : `目标 ${fmt(challenge.score)}`;
      $('target').classList.toggle('done', beat);
    }
    if (s.phase === 'done' && !result) finish();
  }

  function start() {
    fast = false;
    result = null;
    race.start();
    $('intro').hidden = true;
    $('result').hidden = true;
    render();
  }

  function human(action) {
    if (race.state.phase !== 'running') return;
    const ev = race.humanAction(action);
    if (!ev) return;
    if (ev.gain) {
      const el = document.createElement('span');
      el.className = 'gain';
      el.textContent = `+${ev.gain}`;
      $('hs-wrap').appendChild(el);
      setTimeout(() => el.remove(), 800);
    }
    render();
  }

  function fastForward() {
    fast = true;
    requestAnimationFrame(function frame() {
      if (!fast) return;
      const t0 = performance.now();
      while (race.state.phase === 'running' && performance.now() - t0 < FAST_BUDGET_MS) race.tick();
      if (race.state.phase !== 'running') fast = false;
      render(true);
      if (fast) requestAnimationFrame(frame);
    });
  }

  function finish() {
    const side = (k) => ({ ...race.state[k], steps: race[k].lastEvents.length });
    result = { human: side('left'), ai: side('right'), winner: race.state.winner };
    const { human: h } = result;
    const newBest = h.score > store.get();
    if (newBest) store.set(h.score);
    $('verdict').textContent = { left: '你赢了 AI！', right: 'AI 赢下这一局' }[result.winner] ?? '平局！';
    $('verdict').className = result.winner ?? '';
    const vs = challenge && (h.score > challenge.score ? `超过好友 ${fmt(challenge.score)} 分 ✓`
      : `距好友的 ${fmt(challenge.score)} 分还差 ${fmt(challenge.score - h.score)}`);
    $('compare').textContent = [vs, newBest && '刷新个人最佳！'].filter(Boolean).join(' · ');
    const canvas = drawPoster(result, BASE_URL);
    $('poster').src = canvas.toDataURL('image/png');
    file = null;
    posterFile(canvas).then((f) => {
      file = f;
      $('share').textContent = canShareFile(f) ? '分享战报' : '保存战报图';
    });
    setTimeout(() => { $('result').hidden = false; }, 600); // let the last move land first
  }

  // Input: keyboard anywhere, swipe/drag on the human panel.
  document.addEventListener('keydown', (e) => {
    const a = KEYS[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (a === undefined || e.metaKey || e.ctrlKey) return;
    e.preventDefault();
    human(a);
  });
  let p0 = null;
  const pad = $('human-side');
  pad.addEventListener('pointerdown', (e) => { p0 = [e.clientX, e.clientY]; });
  pad.addEventListener('pointercancel', () => { p0 = null; });
  pad.addEventListener('pointerup', (e) => {
    if (!p0) return;
    const dx = e.clientX - p0[0];
    const dy = e.clientY - p0[1];
    p0 = null;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < SWIPE_PX) return;
    human(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : (dy > 0 ? 2 : 0));
  });

  (function pace() {
    if (!fast && race.state.phase === 'running') { race.tick(); render(); }
    setTimeout(pace, aiDelay(race.state));
  })();

  $('start').onclick = start;
  $('again').onclick = start;
  $('restart').onclick = start;
  $('ff').onclick = fastForward;
  $('close').onclick = () => { $('result').hidden = true; };
  $('share').onclick = async () => {
    if (!file) return;
    const r = await shareFile(file, shareText(result), challengeUrl(BASE_URL, result.human));
    if (r === 'downloaded') toast('战报图已保存');
  };
  $('copy').onclick = async () => {
    const msg = `${shareText(result)} ${challengeUrl(BASE_URL, result.human)}`;
    if (await copyText(msg)) toast('挑战链接已复制，发给好友吧');
    else prompt('复制下面的内容发给好友：', msg);
  };

  window.__drive = { race, render, human, fastForward }; // test seam
  $('start').disabled = false;
  $('start').textContent = '开始 PK';
  render();
}

intro();
loadModel('./weights.json').then((m) => {
  const model = { forward: (obs) => forward(m, obs) };
  model.forward([Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => new Array(14).fill(0)))]); // warm up kernels
  boot(model);
}, (err) => {
  $('start').textContent = '模型加载失败，点击重试';
  $('start').disabled = false;
  $('start').onclick = () => location.reload();
  console.error(err);
});
