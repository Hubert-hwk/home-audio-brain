import './styles.css';
import { setAuthToken, setUnauthorizedHandler } from './api';
import { registerRouteHandlers } from './router';
import { SUPPORTED_LANGS, applyStaticI18n, state, t } from './state';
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

function openAuthModal(): void {
  const dlg = document.getElementById('authModal') as HTMLDialogElement | null;
  const errEl = document.getElementById('authError');
  const inp = document.getElementById('authTokenInput') as HTMLInputElement | null;
  if (!dlg || dlg.open) return;
  if (errEl) errEl.textContent = '';
  if (typeof dlg.showModal === 'function') dlg.showModal();
  else dlg.setAttribute('open', '');
  inp?.focus();
}

async function bootstrapApp(): Promise<void> {
  await loadStats();
  await loadHealth();
  await loadCalendar(state.currentMonth);
  if (state.selectedDate) await selectDay(state.selectedDate);
}

function bindAuthModal(): void {
  setUnauthorizedHandler(openAuthModal);
  const form = document.getElementById('authForm');
  form?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const dlg = document.getElementById('authModal') as HTMLDialogElement | null;
    const inp = document.getElementById('authTokenInput') as HTMLInputElement | null;
    const errEl = document.getElementById('authError');
    const btn = document.getElementById('authSubmitBtn') as HTMLButtonElement | null;
    const token = (inp?.value || '').trim();
    if (!token) return;
    if (btn) {
      btn.disabled = true;
      btn.textContent = t('auth.verifying');
    }
    if (errEl) errEl.textContent = '';
    try {
      const res = await fetch('/api/stats', {
        headers: { 'X-Token': token, 'X-Lang': state.lang },
      });
      if (!res.ok) {
        if (errEl) errEl.textContent = t('auth.invalid');
        inp?.select();
        return;
      }
      setAuthToken(token);
      if (inp) inp.value = '';
      if (dlg) {
        if (typeof dlg.close === 'function') dlg.close();
        else dlg.removeAttribute('open');
      }
      await bootstrapApp();
    } catch {
      if (errEl) errEl.textContent = t('auth.invalid');
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = t('auth.submit');
      }
    }
  });
}

bindDrawer();
bindAudioDock();
bindCopyCommands();
bindModals();
bindGlobalControls();
bindAuthModal();

void (async function init(): Promise<void> {
  applyStaticI18n();
  await bootstrapApp();
})();
