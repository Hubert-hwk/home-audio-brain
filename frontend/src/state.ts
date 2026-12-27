import type { AppState, Lang } from './types';

// Keep type-only import of COMPILED_LOCALES so tsc enforces zh/en/ja key parity at build time.
export type { DictSchema, I18nKey } from './i18n';

const i18nNode = document.getElementById('hab-i18n-data');
export const I18N: Record<Lang, Record<string, string>> = JSON.parse(
  i18nNode?.textContent || '{"zh":{},"en":{},"ja":{}}'
);

export const SUPPORTED_LANGS: readonly Lang[] = ['zh', 'en', 'ja'];
const HTML_LANG_MAP: Record<Lang, string> = { zh: 'zh-CN', en: 'en', ja: 'ja' };
export const MONTHS_EN = [
  'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
] as const;

export const WEEKDAYS_LONG: Record<Lang, readonly string[]> = {
  zh: ['星期日', '星期一', '星期二', '星期三', '星期四', '星期五', '星期六'],
  en: ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'],
  ja: ['日曜日', '月曜日', '火曜日', '水曜日', '木曜日', '金曜日', '土曜日'],
};

export const WEEKDAYS_SHORT: Record<Lang, readonly string[]> = {
  zh: ['周日', '周一', '周二', '周三', '周四', '周五', '周六'],
  en: ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'],
  ja: ['日', '月', '火', '水', '木', '金', '土'],
};

export const SCENE_IDS = ['', 'social', 'monologue', 'meeting', 'ambient'] as const;

function isLang(value: string): value is Lang {
  return (SUPPORTED_LANGS as readonly string[]).includes(value);
}

export function detectInitialLang(): Lang {
  const urlLang = (new URLSearchParams(window.location.search).get('lang') || '').toLowerCase();
  if (isLang(urlLang)) return urlLang;
  const saved = (localStorage.getItem('hab_lang') || '').toLowerCase();
  if (isLang(saved)) return saved;
  const nav = (navigator.language || 'en').toLowerCase();
  if (nav.startsWith('ja')) return 'ja';
  if (nav.startsWith('zh')) return 'zh';
  return 'en';
}

export const state: AppState = {
  lang: detectInitialLang(),
  currentMonth: new Date().toISOString().slice(0, 7),
  selectedDate: null,
  latestDate: null,
  calendarDays: {},
  activeScene: '',
  activeSpeaker: '',
  activeView: 'day',
  digestMode: 'week:current',
  commitStatus: 'open',
  query: '',
  stats: null,
  drawerOpen: false,
};

export function t(key: string, vars: Record<string, string | number | null | undefined> | null = null): string {
  const dict = I18N[state.lang] || I18N.en;
  let str = dict[key] ?? I18N.en[key] ?? I18N.zh[key] ?? key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      str = str.replaceAll(`{${k}}`, String(v ?? ''));
    }
  }
  return str;
}

export function sceneLabel(sceneId: string): string {
  if (!sceneId) return t('scene.all');
  return t(`scene.${sceneId}`);
}

export function moodLabel(moodKey?: string): string {
  return t(`mood.${moodKey || 'calm'}`);
}

export function sourceKindLabel(kind: string, fallback?: string): string {
  const k = `source.${kind}`;
  if ((I18N[state.lang] || {})[k]) return t(k);
  return fallback || kind;
}

export function formatMonthHeader(year: number, month: number): string {
  if (state.lang === 'en') return `${MONTHS_EN[month - 1] ?? ''} ${year}`;
  if (state.lang === 'ja') return `${year}年${month}月`;
  return `${year}年 ${month}月`;
}

export function formatWeekdayShort(dateStr: string): string {
  const parts = dateStr.split('-').map(Number);
  const dt = new Date(parts[0] ?? 2026, (parts[1] ?? 1) - 1, parts[2] ?? 1);
  return (WEEKDAYS_SHORT[state.lang] || WEEKDAYS_SHORT.en)[dt.getDay()] ?? '';
}

export function applyStaticI18n(): void {
  document.documentElement.lang = HTML_LANG_MAP[state.lang] || 'en';
  document.title = t('page.title');
  for (const node of document.querySelectorAll('[data-i18n]')) {
    const key = node.getAttribute('data-i18n');
    if (key) node.textContent = t(key);
  }
  for (const node of document.querySelectorAll('[data-i18n-placeholder]')) {
    const key = node.getAttribute('data-i18n-placeholder');
    if (key) node.setAttribute('placeholder', t(key));
  }
  for (const node of document.querySelectorAll('[data-i18n-title]')) {
    const key = node.getAttribute('data-i18n-title');
    if (key) node.setAttribute('title', t(key));
  }
  for (const node of document.querySelectorAll('[data-i18n-aria-label]')) {
    const key = node.getAttribute('data-i18n-aria-label');
    if (key) node.setAttribute('aria-label', t(key));
  }
  for (const selId of ['langSelect', 'mobileLangSelect']) {
    const sel = document.getElementById(selId) as HTMLSelectElement | null;
    if (sel && sel.value !== state.lang) sel.value = state.lang;
  }
}

export function updateMobileContext(labelText: string): void {
  const ctx = document.getElementById('mobileContextLabel');
  if (ctx) ctx.textContent = labelText ? `· ${labelText}` : '';
}

export function isIgnoredSpeaker(speaker: string): boolean {
  const clean = (speaker || '').trim();
  if (!clean) return false;
  if (clean.startsWith('Ambient_')) return true;
  const list = state.stats?.ignored_speakers || [];
  return list.includes(clean);
}
