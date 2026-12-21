import { fetchJson } from '../api';
import { state, t, updateMobileContext } from '../state';
import type { CommitmentStatus, CommitmentsResponse } from '../types';
import { el, getDetailRoot } from '../utils/dom';
import { renderCommitmentCard } from './moments';

export async function loadCommitmentsView(): Promise<void> {
  updateMobileContext(t('nav.commitments'));
  const root = getDetailRoot();
  root.replaceChildren(el('div', 'empty-canvas', t('commit.loading')));
  const data = await fetchJson<CommitmentsResponse>(
    `/api/commitments?status=${encodeURIComponent(state.commitStatus)}`
  );
  root.replaceChildren();

  const header = el('header', 'entry-header');
  header.appendChild(el('div', 'entry-kicker', t('commit.kicker')));
  header.appendChild(el('h1', 'entry-title', t('commit.title')));
  header.appendChild(el('div', 'entry-meta', t('commit.total', { count: data.count })));
  root.appendChild(header);

  const pills = el('div', 'filter-pills');
  const options: Array<[CommitmentStatus, string]> = [
    ['open', t('commit.filter_open')],
    ['done', t('commit.filter_done')],
    ['all', t('commit.filter_all')],
  ];
  for (const [st, lbl] of options) {
    const b = el('button', state.commitStatus === st ? 'pill-btn active' : 'pill-btn', lbl);
    b.type = 'button';
    b.addEventListener('click', () => {
      state.commitStatus = st;
      void loadCommitmentsView();
    });
    pills.appendChild(b);
  }
  root.appendChild(pills);

  if (!data.commitments.length) {
    const empty = el('div', 'empty-canvas');
    empty.appendChild(el('p', '', t('commit.empty')));
    root.appendChild(empty);
    return;
  }

  const list = el('div', 'commit-list');
  for (const c of data.commitments) {
    list.appendChild(renderCommitmentCard(c, loadCommitmentsView));
  }
  root.appendChild(list);
}
