import { MONTHS_EN, WEEKDAYS_LONG, isIgnoredSpeaker, state, t } from '../state';

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string | number | null
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

let toastTimer: number | null = null;
export function showToast(msg: string): void {
  const box = document.getElementById('toast');
  if (!box) return;
  box.textContent = msg;
  box.classList.add('show');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => box.classList.remove('show'), 3600);
}

export function fmtDuration(sec: number | undefined | null): string {
  const s = Math.round(Number(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return t('dur.hm', { h, m });
  if (m > 0) return t('dur.m', { m });
  return t('dur.s', { s: r });
}

export function parseDateTitle(dateStr: string): { year: number; md: string; weekday: string } {
  const parts = dateStr.split('-').map(Number);
  const y = parts[0] ?? 2026;
  const m = parts[1] ?? 1;
  const d = parts[2] ?? 1;
  const dt = new Date(y, m - 1, d);
  const weekday = (WEEKDAYS_LONG[state.lang] || WEEKDAYS_LONG.en)[dt.getDay()] ?? '';
  let md = `${m}月 ${d}日`;
  if (state.lang === 'en') md = `${MONTHS_EN[m - 1] ?? ''} ${d}`;
  else if (state.lang === 'ja') md = `${m}月${d}日`;
  return { year: y, md, weekday };
}

export function personDotClass(name: string): string {
  if (name === '我' || name === '我本人' || name === 'Me' || name === '自分') return 'person-dot';
  if (isIgnoredSpeaker(name) || name.startsWith('Speaker_') || name === 'Misc_Other') {
    return 'person-dot muted';
  }
  return 'person-dot sage';
}

export function displaySpeaker(name: string): string {
  if (name === '我' || name === '我本人') {
    if (state.lang === 'en') return 'Me';
    if (state.lang === 'ja') return '自分';
  }
  return name;
}

export function parseTsToSec(ts: string): number {
  const parts = String(ts || '').split(':').map(Number);
  if (parts.some(Number.isNaN)) return 0;
  if (parts.length === 3) return (parts[0] ?? 0) * 3600 + (parts[1] ?? 0) * 60 + (parts[2] ?? 0);
  if (parts.length === 2) return (parts[0] ?? 0) * 60 + (parts[1] ?? 0);
  return 0;
}

export function getDetailRoot(): HTMLElement {
  const root = document.getElementById('detailRoot');
  if (!root) throw new Error('Missing #detailRoot');
  return root;
}

export function errMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
