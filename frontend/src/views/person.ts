import { fetchJson } from '../api';
import { t, updateMobileContext } from '../state';
import type { PersonProfileResponse } from '../types';
import { displaySpeaker, el, fmtDuration, getDetailRoot } from '../utils/dom';
import { makeHeaderActions } from './modals';
import { renderCommitmentCard, renderMomentRow } from './moments';

export async function loadPersonView(name: string): Promise<void> {
  const shownName = displaySpeaker(name);
  updateMobileContext(shownName);
  const root = getDetailRoot();
  root.replaceChildren(el('div', 'empty-canvas', t('person.loading', { name: shownName })));
  const profile = await fetchJson<PersonProfileResponse>(
    `/api/person/${encodeURIComponent(name)}`
  );
  root.replaceChildren();

  const header = el('header', 'entry-header');
  header.appendChild(el('div', 'entry-kicker', t('person.kicker')));
  const titleRow = el('div', 'entry-title-row');
  titleRow.append(el('h1', 'entry-title', displaySpeaker(profile.name)), makeHeaderActions({ person: profile.name }));
  header.appendChild(titleRow);
  header.appendChild(
    el(
      'div',
      'entry-meta',
      profile.last_seen ? t('person.last_seen', { date: profile.last_seen }) : t('person.no_date')
    )
  );
  root.appendChild(header);

  const cards = el('div', 'profile-cards');
  const statsRows: Array<[string, string]> = [
    [
      t('person.stat_interactions'),
      t('person.stat_interactions_val', { count: profile.interaction_count }),
    ],
    [t('person.stat_duration'), fmtDuration(profile.total_duration_sec)],
    [
      t('person.stat_open_commits'),
      t('person.stat_open_commits_val', { count: profile.open_commitments.length }),
    ],
  ];
  for (const [lbl, val] of statsRows) {
    const sc = el('div', 'stat-card');
    sc.appendChild(el('div', 'stat-label', lbl));
    sc.appendChild(el('div', 'stat-val', val));
    cards.appendChild(sc);
  }
  root.appendChild(cards);

  if (profile.open_commitments.length) {
    const sec = el('section', 'diary-section');
    sec.appendChild(el('h2', 'section-eyebrow', t('person.open_eyebrow')));
    const clist = el('div', 'commit-list');
    for (const c of profile.open_commitments) {
      clist.appendChild(renderCommitmentCard(c, () => loadPersonView(name)));
    }
    sec.appendChild(clist);
    root.appendChild(sec);
  }

  const sec2 = el('section');
  sec2.appendChild(el('h2', 'section-eyebrow', t('person.memories_eyebrow')));
  if (!profile.recent_memories.length) {
    sec2.appendChild(el('div', 'empty-canvas', t('person.empty')));
  } else {
    const mlist = el('div', 'moments-list');
    for (const item of profile.recent_memories) {
      mlist.appendChild(renderMomentRow(item, true));
    }
    sec2.appendChild(mlist);
  }
  root.appendChild(sec2);
}
