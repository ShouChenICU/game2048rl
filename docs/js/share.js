// Score sharing: challenge links (?s=score&m=maxTile), share copy, and a
// canvas-drawn result poster (1080×1350) shared via Web Share or download.
import { tileColors } from './board.js';

const FONT = 'system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif';
const W = 1080;
const H = 1350;
const HUMAN = '#ff8a3d';
const AI = '#38d9f5';
const TEXT = '#e6ebff';
const MUTED = '#8a94b8';
const MAX_SCORE = 1e7;

export const fmt = (n) => n.toLocaleString('en-US');

/** Parse a friend's challenge from a query string; null if absent/invalid. */
export function parseChallenge(search) {
  const p = new URLSearchParams(search);
  const score = Number(p.get('s'));
  const maxTile = Number(p.get('m'));
  const ok = Number.isInteger(score) && score > 0 && score < MAX_SCORE
    && Number.isInteger(maxTile) && maxTile >= 2 && maxTile <= 131072 && !(maxTile & (maxTile - 1));
  return ok ? { score, maxTile } : null;
}

export const challengeUrl = (base, { score, maxTile }) => `${base}?s=${score}&m=${maxTile}`;

export function shareText({ human, ai, winner }) {
  const tag = '「2048 人机对决」';
  if (winner === 'left') return `我在${tag}以 ${fmt(human.score)} : ${fmt(ai.score)} 赢了强化学习 AI！你也来试试？`;
  if (winner === null) return `我在${tag}和强化学习 AI 战平了（${fmt(human.score)} 分）！你能赢它吗？`;
  return `我在${tag}拿了 ${fmt(human.score)} 分（最大块 ${human.maxTile}），AI 拿了 ${fmt(ai.score)} 分。你能赢过 AI 吗？`;
}

function text(g, s, x, y, font, color, align = 'center') {
  g.font = font;
  g.fillStyle = color;
  g.textAlign = align;
  g.fillText(s, x, y);
}

function glow(g, x, y, r, color) {
  const grad = g.createRadialGradient(x, y, 0, x, y, r);
  grad.addColorStop(0, color);
  grad.addColorStop(1, 'transparent');
  g.fillStyle = grad;
  g.fillRect(0, 0, W, H);
}

function card(g, x, y, w, h, label, side, color, won) {
  g.beginPath();
  g.roundRect(x, y, w, h, 28);
  g.fillStyle = 'rgba(255,255,255,0.045)';
  g.fill();
  g.lineWidth = won ? 4 : 2;
  g.strokeStyle = won ? color : 'rgba(255,255,255,0.1)';
  g.stroke();
  g.fillStyle = color;
  g.beginPath();
  g.arc(x + 48, y + 58, 10, 0, Math.PI * 2);
  g.fill();
  text(g, label, x + 70, y + 70, `700 34px ${FONT}`, TEXT, 'left');
  if (won) text(g, 'WIN', x + w - 36, y + 70, `900 30px ${FONT}`, color, 'right');
  text(g, fmt(side.score), x + w / 2, y + 180, `800 96px ${FONT}`, color);
  text(g, `最大块 ${side.maxTile} · ${side.steps} 步`, x + w / 2, y + 238, `500 30px ${FONT}`, MUTED);
}

function board(g, x, y, size, cells) {
  const pad = 18;
  const gap = 14;
  const cell = (size - 2 * pad - 3 * gap) / 4;
  g.beginPath();
  g.roundRect(x, y, size, size, 26);
  g.fillStyle = '#111a30';
  g.fill();
  cells.forEach((v, i) => {
    const cx = x + pad + (i & 3) * (cell + gap);
    const cy = y + pad + (i >> 2) * (cell + gap);
    const [bg, fg] = v ? tileColors(v) : ['#1a2540'];
    g.beginPath();
    g.roundRect(cx, cy, cell, cell, 14);
    g.fillStyle = bg;
    g.fill();
    if (!v) return;
    g.textBaseline = 'middle';
    text(g, String(v), cx + cell / 2, cy + cell / 2 + 2, `800 ${[48, 48, 40, 32, 26][String(v).length - 1]}px ${FONT}`, fg);
    g.textBaseline = 'alphabetic';
  });
}

/** Draw the result poster; `r` = { human, ai, winner }, sides carry score/maxTile/steps/board. */
export function drawPoster(r, url) {
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const g = c.getContext('2d');
  const bg = g.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#0d1428');
  bg.addColorStop(1, '#060912');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);
  glow(g, 120, 80, 620, 'rgba(255,138,61,0.20)');
  glow(g, 960, 120, 620, 'rgba(56,217,245,0.18)');

  text(g, '2048 · 人机对决', W / 2, 124, `800 58px ${FONT}`, TEXT);
  text(g, 'HUMAN  vs  PPO AGENT', W / 2, 178, `600 28px ${FONT}`, MUTED);
  const [verdict, vColor] = r.winner === 'left' ? ['我赢了 AI！', HUMAN]
    : r.winner === 'right' ? ['惜败 AI', AI] : ['与 AI 战平', TEXT];
  text(g, verdict, W / 2, 300, `900 100px ${FONT}`, vColor);

  card(g, 60, 360, 460, 290, '我', r.human, HUMAN, r.winner === 'left');
  card(g, 560, 360, 460, 290, 'AI', r.ai, AI, r.winner === 'right');
  board(g, 60, 690, 460, r.human.board);
  board(g, 560, 690, 460, r.ai.board);

  text(g, r.winner === 'left' ? '我做到了，轮到你了！' : '你能赢过 AI 吗？', W / 2, 1238, `800 52px ${FONT}`, TEXT);
  text(g, url.replace(/^https?:\/\//, '').replace(/\?.*$/, ''), W / 2, 1294, `500 28px ${FONT}`, MUTED);
  return c;
}

export const posterFile = (canvas) => new Promise((resolve) =>
  canvas.toBlob((b) => resolve(new File([b], '2048-pk.png', { type: 'image/png' })), 'image/png'));

export const canShareFile = (file) => Boolean(navigator.canShare?.({ files: [file] }));

/** System share sheet when files are shareable, else download. */
export async function shareFile(file, text, url) {
  if (canShareFile(file)) {
    try {
      await navigator.share({ files: [file], text: `${text} ${url}` });
      return 'shared';
    } catch (e) {
      if (e.name === 'AbortError') return 'cancelled';
    }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = file.name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  return 'downloaded';
}

export async function copyText(s) {
  try {
    await navigator.clipboard.writeText(s);
    return true;
  } catch {
    return false;
  }
}
