import { fetchJson } from '../api';
import { getHandlers } from '../router';
import { isIgnoredSpeaker, moodLabel, state, t, updateMobileContext } from '../state';
import type { DayResponse } from '../types';
import { displaySpeaker, el, fmtDuration, getDetailRoot, parseDateTitle, personDotClass } from '../utils/dom';
import { renderSafeMarkdown } from '../utils/markdown';
import { makeHeaderActions } from './modals';
import { renderMomentRow } from './moments';

export async function selectDay(dateStr: string): Promise<void> {
  const handlers = getHandlers();
  state.activeView = 'day';
  state.selectedDate = dateStr;
  updateMobileContext(dateStr);
  const parts = state.currentMonth.split('-').map(Number);
  handlers.renderCalendar(parts[0] ?? 2026, parts[1] ?? 1);

  const root = getDetailRoot();
  root.replaceChildren(el('div', 'empty-canvas', t('day.loading_date', { date: dateStr })));

  const day = await fetchJson<DayResponse>(`/api/day/${encodeURIComponent(dateStr)}`);
  root.replaceChildren();

  const info = parseDateTitle(day.date);
  const header = el('header', 'entry-header');
  header.appendChild(el('div', 'entry-kicker', `${info.year} · ${info.weekday}`));
  const titleRow = el('div', 'entry-title-row');
  titleRow.append(el('h1', 'entry-title', info.md), makeHeaderActions({ date: day.date }));
  header.appendChild(titleRow);

  const meta = el('div', 'entry-meta');
  meta.append(
    el('span', '', t('day.segments_count', { count: day.count })),
    el('span', 'meta-sep', '·'),
    el('span', '', t('day.voice_duration', { duration: fmtDuration(day.total_duration_sec) }))
  );
  if (day.mood && day.mood.overall && day.mood.overall.total_utterances > 0) {
    const ov = day.mood.overall;
    const pill = el(
      'span',
      `mood-pill ${ov.dominant}`,
      `${ov.dominant_emoji} ${moodLabel(ov.dominant)}`
    );
    const r = ov.ratios || {};
    pill.title = t('day.mood_tooltip', {
      happy: Math.round((r.happy || 0) * 100),
      calm: Math.round((r.calm || 0) * 100),
      sad: Math.round((r.sad || 0) * 100),
      tense: Math.round((r.tense || 0) * 100),
    });
    meta.append(el('span', 'meta-sep', '·'), pill);
  }
  header.appendChild(meta);

  const people = (day.speakers || []).filter(
    (s) => !isIgnoredSpeaker(s) && !s.startsWith('Speaker_')
  );
  if (people.length) {
    const strip = el('div', 'people-strip');
    for (const spk of people) {
      const tag = el('button', 'person-tag clickable');
      tag.type = 'button';
      tag.title = t('day.person_title', { name: displaySpeaker(spk) });
      tag.appendChild(el('span', personDotClass(spk)));
      tag.appendChild(document.createTextNode(displaySpeaker(spk)));
      tag.addEventListener('click', () => {
        state.activeSpeaker = spk;
        state.activeScene = '';
        state.activeView = 'person';
        handlers.renderSidebarNav();
        void handlers.loadPersonView(spk);
      });
      strip.appendChild(tag);
    }
    header.appendChild(strip);
  }
  root.appendChild(header);

  if (!day.count && !day.daily_journal) {
    const empty = el('div', 'empty-canvas');
    empty.appendChild(el('p', '', t('day.empty', { date: info.md })));
    root.appendChild(empty);
    return;
  }

  if (day.daily_journal) {
    const sec = el('section', 'diary-section');
    sec.appendChild(el('h2', 'section-eyebrow', t('day.journal_eyebrow')));
    const card = el('div', 'diary-prose');
    card.appendChild(renderSafeMarkdown(day.daily_journal));
    sec.appendChild(card);
    root.appendChild(sec);
  }

  if (day.memories && day.memories.length) {
    const sec = el('section');
    sec.appendChild(el('h2', 'section-eyebrow', t('day.timeline_eyebrow')));
    const list = el('div', 'moments-list');
    for (const item of day.memories) {
      list.appendChild(renderMomentRow(item, false));
    }
    sec.appendChild(list);
    root.appendChild(sec);
  }
}
