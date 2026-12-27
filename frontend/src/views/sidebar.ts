import { fetchJson } from '../api';
import { getHandlers } from '../router';
import { SCENE_IDS, formatMonthHeader, isIgnoredSpeaker, sceneLabel, state, t } from '../state';
import type { CalendarResponse, StatsResponse } from '../types';
import { displaySpeaker, el, fmtDuration, personDotClass } from '../utils/dom';

const mobileMedia = window.matchMedia('(max-width: 860px)');

export function openDrawer(): void {
  if (!mobileMedia.matches) return;
  const sidebar = document.getElementById('sidebarDrawer');
  const backdrop = document.getElementById('drawerBackdrop');
  const openBtn = document.getElementById('drawerOpenBtn');
  const closeBtn = document.getElementById('drawerCloseBtn');
  const mainEl = document.getElementById('mainCanvas') as (HTMLElement & { inert: boolean }) | null;
  if (!sidebar) return;
  state.drawerOpen = true;
  sidebar.classList.add('drawer-open');
  sidebar.setAttribute('role', 'dialog');
  sidebar.setAttribute('aria-modal', 'true');
  backdrop?.classList.add('open');
  openBtn?.setAttribute('aria-expanded', 'true');
  if (mainEl) mainEl.inert = true;
  closeBtn?.focus({ preventScroll: true });
}

export function closeDrawer({ restoreFocus = true }: { restoreFocus?: boolean } = {}): void {
  const sidebar = document.getElementById('sidebarDrawer');
  const backdrop = document.getElementById('drawerBackdrop');
  const openBtn = document.getElementById('drawerOpenBtn');
  const mainEl = document.getElementById('mainCanvas') as (HTMLElement & { inert: boolean }) | null;
  if (!sidebar) return;
  const wasOpen = state.drawerOpen;
  state.drawerOpen = false;
  sidebar.classList.remove('drawer-open');
  sidebar.removeAttribute('role');
  sidebar.removeAttribute('aria-modal');
  backdrop?.classList.remove('open');
  openBtn?.setAttribute('aria-expanded', 'false');
  if (mainEl) mainEl.inert = false;
  if (wasOpen && restoreFocus && mobileMedia.matches) {
    openBtn?.focus({ preventScroll: true });
  }
}

export function bindDrawer(): void {
  document.getElementById('drawerOpenBtn')?.addEventListener('click', openDrawer);
  document.getElementById('drawerCloseBtn')?.addEventListener('click', () => {
    closeDrawer({ restoreFocus: true });
  });
  document.getElementById('drawerBackdrop')?.addEventListener('click', () => {
    closeDrawer({ restoreFocus: true });
  });
  mobileMedia.addEventListener('change', (e) => {
    if (!e.matches) closeDrawer({ restoreFocus: false });
  });
}

export function renderSidebarFooter(): void {
  const footer = document.getElementById('sidebarFooter');
  if (!footer || !state.stats) return;
  footer.replaceChildren(
    el('span', '', t('footer.memories', { count: state.stats.total_memories })),
    el('span', '', fmtDuration(state.stats.total_duration_sec))
  );
}

export function renderSidebarNav(): void {
  const handlers = getHandlers();
  const actionNav = document.getElementById('actionNav');
  if (actionNav) {
    actionNav.replaceChildren();

    const makeActionItem = (
      active: boolean,
      label: string,
      countText: string,
      onClick: () => void
    ): HTMLButtonElement => {
      const btn = el('button', active ? 'nav-item active' : 'nav-item');
      btn.type = 'button';
      btn.appendChild(el('span', 'nav-left', label));
      btn.appendChild(el('span', 'nav-count', countText));
      btn.addEventListener('click', onClick);
      return btn;
    };

    actionNav.appendChild(
      makeActionItem(
        state.activeView === 'commitments',
        t('nav.commitments'),
        String((state.stats && state.stats.open_commitments) || 0),
        () => {
          state.activeView = 'commitments';
          state.activeScene = '';
          state.activeSpeaker = '';
          state.query = '';
          closeDrawer({ restoreFocus: false });
          renderSidebarNav();
          void handlers.loadCommitmentsView();
        }
      )
    );

    actionNav.appendChild(
      makeActionItem(
        state.activeView === 'discover',
        t('nav.discover'),
        state.discoverCount !== undefined ? String(state.discoverCount) : '·',
        () => {
          state.activeView = 'discover';
          state.activeScene = '';
          state.activeSpeaker = '';
          state.query = '';
          closeDrawer({ restoreFocus: false });
          renderSidebarNav();
          void handlers.loadDiscoverView();
        }
      )
    );

    actionNav.appendChild(
      makeActionItem(state.activeView === 'digest', t('nav.digest'), '✦', () => {
        state.activeView = 'digest';
        state.activeScene = '';
        state.activeSpeaker = '';
        state.query = '';
        closeDrawer({ restoreFocus: false });
        renderSidebarNav();
        void handlers.loadDigestView(state.digestMode || 'week:current');
      })
    );

    actionNav.appendChild(
      makeActionItem(
        state.activeView === 'hotwords',
        t('nav.hotwords'),
        state.hotwordsCount !== undefined ? String(state.hotwordsCount) : '·',
        () => {
          state.activeView = 'hotwords';
          state.activeScene = '';
          state.activeSpeaker = '';
          state.query = '';
          closeDrawer({ restoreFocus: false });
          renderSidebarNav();
          void handlers.loadHotwordsView();
        }
      )
    );
  }

  const sceneNav = document.getElementById('sceneNav');
  if (sceneNav) {
    sceneNav.replaceChildren();
    const byScene = (state.stats && state.stats.by_scene) || {};
    for (const scId of SCENE_IDS) {
      const isActive =
        state.activeView !== 'commitments' &&
        state.activeView !== 'discover' &&
        state.activeView !== 'digest' &&
        state.activeView !== 'hotwords' &&
        state.activeView !== 'person' &&
        !state.query &&
        !state.activeSpeaker &&
        state.activeScene === scId;
      const btn = el('button', isActive ? 'nav-item active' : 'nav-item');
      btn.type = 'button';
      btn.appendChild(el('span', 'nav-left', sceneLabel(scId)));
      const cnt = scId ? byScene[scId] || 0 : state.stats ? state.stats.total_memories : 0;
      btn.appendChild(el('span', 'nav-count', String(cnt)));
      btn.addEventListener('click', () => {
        state.activeScene = scId;
        state.activeSpeaker = '';
        state.query = '';
        state.activeView = scId ? 'search' : 'day';
        const searchInput = document.getElementById('searchInput') as HTMLInputElement | null;
        if (searchInput) searchInput.value = '';
        closeDrawer({ restoreFocus: false });
        renderSidebarNav();
        if (!scId && state.selectedDate) void handlers.selectDay(state.selectedDate);
        else void handlers.runFilteredView();
      });
      sceneNav.appendChild(btn);
    }
  }

  const spkNav = document.getElementById('speakerNav');
  if (spkNav) {
    spkNav.replaceChildren();
    const speakers = ((state.stats && state.stats.known_speakers) || [])
      .filter((s) => !isIgnoredSpeaker(s) && !s.startsWith('Speaker_'))
      .slice(0, 8);
    for (const spk of speakers) {
      const isActive =
        state.activeSpeaker === spk &&
        (state.activeView === 'person' || state.activeView === 'search');
      const btn = el('button', isActive ? 'nav-item active' : 'nav-item');
      btn.type = 'button';
      const left = el('span', 'nav-left');
      left.appendChild(el('span', personDotClass(spk)));
      left.appendChild(document.createTextNode(displaySpeaker(spk)));
      btn.appendChild(left);
      btn.addEventListener('click', () => {
        closeDrawer({ restoreFocus: false });
        if (isActive) {
          state.activeSpeaker = '';
          state.activeView = 'day';
          renderSidebarNav();
          if (state.selectedDate) void handlers.selectDay(state.selectedDate);
        } else {
          state.activeSpeaker = spk;
          state.activeScene = '';
          state.activeView = 'person';
          renderSidebarNav();
          void handlers.loadPersonView(spk);
        }
      });
      spkNav.appendChild(btn);
    }
  }
}

export async function loadStats(): Promise<void> {
  const stats = await fetchJson<StatsResponse>('/api/stats');
  state.stats = stats;
  state.latestDate = stats.latest_date;
  if (!state.selectedDate && stats.latest_date) {
    state.currentMonth = stats.latest_date.slice(0, 7);
    state.selectedDate = stats.latest_date;
  }
  const demoBanner = document.getElementById('demoBanner');
  if (demoBanner) demoBanner.classList.toggle('show', Boolean(stats.demo_mode));
  renderSidebarFooter();
  renderSidebarNav();
}

export function shiftMonth(ym: string, delta: number): string {
  const parts = ym.split('-').map(Number);
  const d = new Date(parts[0] ?? 2026, (parts[1] ?? 1) - 1 + delta, 1);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`;
}

export async function loadCalendar(ym: string): Promise<void> {
  state.currentMonth = ym;
  const parts = ym.split('-').map(Number);
  const y = parts[0] ?? 2026;
  const m = parts[1] ?? 1;
  const titleEl = document.getElementById('monthTitle');
  if (titleEl) titleEl.textContent = formatMonthHeader(y, m);
  const data = await fetchJson<CalendarResponse>(`/api/calendar?month=${encodeURIComponent(ym)}`);
  state.calendarDays = data.days || {};
  renderCalendar(y, m);
}

export function renderCalendar(year: number, month: number): void {
  const titleEl = document.getElementById('monthTitle');
  if (titleEl) titleEl.textContent = formatMonthHeader(year, month);
  const grid = document.getElementById('calGrid');
  if (!grid) return;
  grid.replaceChildren();
  const firstDay = new Date(year, month - 1, 1);
  const offset = (firstDay.getDay() + 6) % 7;
  const totalDays = new Date(year, month, 0).getDate();

  for (let i = 0; i < offset; i++) grid.appendChild(el('div', 'cal-day empty'));

  for (let d = 1; d <= totalDays; d++) {
    const dateStr = `${year}-${String(month).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
    const info = state.calendarDays[dateStr];
    const cls = ['cal-day'];
    if (info) cls.push('has-data');
    if (
      state.selectedDate === dateStr &&
      !state.activeScene &&
      !state.activeSpeaker &&
      !state.query &&
      state.activeView === 'day'
    ) {
      cls.push('selected');
    }
    const btn = el('button', cls.join(' '), String(d));
    btn.type = 'button';
    if (info) btn.title = t('cal.day_title', { date: dateStr, count: info.count });
    btn.addEventListener('click', () => {
      state.activeScene = '';
      state.activeSpeaker = '';
      state.activeView = 'day';
      state.query = '';
      const searchInput = document.getElementById('searchInput') as HTMLInputElement | null;
      if (searchInput) searchInput.value = '';
      closeDrawer({ restoreFocus: false });
      renderSidebarNav();
      void getHandlers().selectDay(dateStr);
    });
    grid.appendChild(btn);
  }
}
