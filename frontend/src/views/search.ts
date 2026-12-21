import { fetchJson } from '../api';
import { getHandlers } from '../router';
import { sceneLabel, state, t, updateMobileContext } from '../state';
import type { SearchResponse } from '../types';
import { el, getDetailRoot } from '../utils/dom';
import { makeHeaderActions } from './modals';
import { renderMomentRow } from './moments';

export async function runFilteredView(): Promise<void> {
  state.activeView = 'search';
  const params = new URLSearchParams();
  if (state.query) params.set('q', state.query);
  if (state.activeScene) params.set('scene', state.activeScene);
  if (state.activeSpeaker) params.set('speaker', state.activeSpeaker);

  const monthParts = state.currentMonth.split('-').map(Number);
  getHandlers().renderCalendar(monthParts[0] ?? 2026, monthParts[1] ?? 1);

  const res = await fetchJson<SearchResponse>(`/api/search?${params.toString()}`);
  const root = getDetailRoot();
  root.replaceChildren();

  const parts: string[] = [];
  if (state.query) parts.push(`“${state.query}”`);
  if (state.activeScene) parts.push(sceneLabel(state.activeScene));
  if (state.activeSpeaker) parts.push(state.activeSpeaker);
  const viewTitle = parts.join(' · ') || t('search.all_title');
  updateMobileContext(viewTitle);

  const header = el('header', 'entry-header');
  header.appendChild(el('div', 'entry-kicker', t('search.kicker')));
  const titleRow = el('div', 'entry-title-row');
  titleRow.append(
    el('h1', 'entry-title', viewTitle),
    makeHeaderActions({
      q: state.query,
      scene: state.activeScene,
      person: state.activeSpeaker,
    })
  );
  header.appendChild(titleRow);
  header.appendChild(el('div', 'entry-meta', t('search.found_count', { count: res.count })));
  root.appendChild(header);

  if (!res.results.length) {
    const empty = el('div', 'empty-canvas');
    empty.appendChild(el('p', '', t('search.empty')));
    root.appendChild(empty);
    return;
  }

  const list = el('div', 'moments-list');
  for (const item of res.results) {
    list.appendChild(renderMomentRow(item, true));
  }
  root.appendChild(list);
}
