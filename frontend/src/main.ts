import './styles.css';
import { registerRouteHandlers } from './router';
import { SUPPORTED_LANGS, applyStaticI18n, state } from './state';
import type { Lang } from './types';
import { bindCopyCommands } from './utils/clipboard';
import { bindAudioDock } from './views/audio';
import { loadCommitmentsView } from './views/commitments';
import { selectDay } from './views/day';
import { loadDigestView } from './views/digest';
import { loadDiscoverView } from './views/discover';
import { loadHotwordsView } from './views/hotwords';
import { bindModals, closeContextPackModal, loadHealth } from './views/modals';
import { loadPersonView } from './views/person';
import { runFilteredView } from './views/search';
import {
  bindDrawer,
  closeDrawer,
  loadCalendar,
  loadStats,
  renderCalendar,
  renderSidebarNav,
  shiftMonth,
} from './views/sidebar';

async function refreshActiveView(): Promise<void> {
  if (state.activeView === 'commitments') return loadCommitmentsView();
  if (state.activeView === 'discover') return loadDiscoverView();
  if (state.activeView === 'digest') return loadDigestView(state.digestMode || 'week:current');
  if (state.activeView === 'hotwords') return loadHotwordsView();
  if (state.activeView === 'person' && state.activeSpeaker) {
    return loadPersonView(state.activeSpeaker);
  }
  if (state.activeView === 'search') return runFilteredView();
  if (state.selectedDate) return selectDay(state.selectedDate);
}

registerRouteHandlers({
  selectDay,
  runFilteredView,
  loadCommitmentsView,
  loadDiscoverView,
  loadDigestView,
  loadPersonView,
  loadHotwordsView,
  loadStats,
  loadHealth,
  loadCalendar,
  renderCalendar,
  renderSidebarNav,
  refreshActiveView,
});

async function setLanguage(nextLang: string): Promise<void> {
  if (!(SUPPORTED_LANGS as readonly string[]).includes(nextLang) || nextLang === state.lang) {
    return;
  }
  state.lang = nextLang as Lang;
  localStorage.setItem('hab_lang', nextLang);
  state.activeSpeaker = '';
  applyStaticI18n();
  await loadStats();
  const parts = state.currentMonth.split('-').map(Number);
  renderCalendar(parts[0] ?? 2026, parts[1] ?? 1);
  if (state.activeView === 'person') {
    state.activeView = 'day';
    renderSidebarNav();
  }
  await refreshActiveView();
}

const THEMES = ['auto', 'light', 'dark'] as const;
function applyTheme(mode: string): void {
  if (mode === 'auto') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.setAttribute('data-theme', mode);
  localStorage.setItem('hab_theme', mode);
}
function cycleTheme(): void {
  const cur = localStorage.getItem('hab_theme') || 'auto';
  const idx = (THEMES as readonly string[]).indexOf(cur);
  applyTheme(THEMES[(idx + 1) % THEMES.length] ?? 'auto');
}

function bindGlobalControls(): void {
  document.getElementById('langSelect')?.addEventListener('change', (e) => {
    void setLanguage((e.target as HTMLSelectElement).value);
  });
  document.getElementById('mobileLangSelect')?.addEventListener('change', (e) => {
    void setLanguage((e.target as HTMLSelectElement).value);
  });

  applyTheme(localStorage.getItem('hab_theme') || 'auto');
  document.getElementById('themeBtn')?.addEventListener('click', cycleTheme);
  document.getElementById('mobileThemeBtn')?.addEventListener('click', cycleTheme);

  document.getElementById('searchForm')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('searchInput') as HTMLInputElement | null;
    state.query = (input?.value || '').trim();
    closeDrawer({ restoreFocus: false });
    renderSidebarNav();
    if (!state.query && !state.activeScene && !state.activeSpeaker && state.selectedDate) {
      void selectDay(state.selectedDate);
    } else {
      void runFilteredView();
    }
  });

  document.getElementById('prevMonthBtn')?.addEventListener('click', () => {
    void loadCalendar(shiftMonth(state.currentMonth, -1));
  });
  document.getElementById('nextMonthBtn')?.addEventListener('click', () => {
    void loadCalendar(shiftMonth(state.currentMonth, 1));
  });

  document.addEventListener('keydown', (e) => {
    const input = document.getElementById('searchInput') as HTMLInputElement | null;
    const activeTag = document.activeElement?.tagName || '';
    if (
      e.key === '/' &&
      document.activeElement !== input &&
      !['INPUT', 'TEXTAREA', 'SELECT'].includes(activeTag)
    ) {
      e.preventDefault();
      input?.focus();
      return;
    }
    if (e.key === 'Escape') {
      const packModal = document.getElementById('contextPackModal');
      if (packModal && packModal.classList.contains('open')) {
        closeContextPackModal();
        return;
      }
      const openModal = document.querySelector('.modal-backdrop.open');
      if (openModal) {
        openModal.classList.remove('open');
        return;
      }
      if (state.drawerOpen) {
        closeDrawer({ restoreFocus: true });
        return;
      }
      if (document.activeElement === input && input) {
        input.value = '';
        input.blur();
        state.query = '';
        if (state.selectedDate && !state.activeScene && !state.activeSpeaker) {
          void selectDay(state.selectedDate);
        }
      }
    }
  });
}

bindDrawer();
bindAudioDock();
bindCopyCommands();
bindModals();
bindGlobalControls();

void (async function init(): Promise<void> {
  applyStaticI18n();
  await loadStats();
  await loadHealth();
  await loadCalendar(state.currentMonth);
  if (state.selectedDate) await selectDay(state.selectedDate);
})();
