import { fetchJson, postJson } from '../api';
import { getHandlers } from '../router';
import { state, t, updateMobileContext } from '../state';
import type { DiscoverResponse } from '../types';
import { el, errMessage, getDetailRoot, showToast } from '../utils/dom';
import { playAudioSnippet } from './audio';

export async function loadDiscoverView(): Promise<void> {
  const handlers = getHandlers();
  updateMobileContext(t('nav.discover'));
  const root = getDetailRoot();
  root.replaceChildren(el('div', 'empty-canvas', t('discover.loading')));
  try {
    const data = await fetchJson<DiscoverResponse>('/api/speakers/discover?days=14&min_samples=3');
    const hiddenIds = new Set<string>(
      JSON.parse(sessionStorage.getItem('hab_dismissed_clusters') || '[]') as string[]
    );
    const clusters = (data.clusters || []).filter((c) => !hiddenIds.has(c.cluster_id));
    state.discoverCount = clusters.length;
    handlers.renderSidebarNav();

    root.replaceChildren();
    const header = el('header', 'entry-header');
    header.appendChild(el('div', 'entry-kicker', t('discover.kicker')));
    header.appendChild(el('h1', 'entry-title', t('discover.title')));
    header.appendChild(
      el('div', 'entry-meta', t('discover.meta', { days: data.days, count: clusters.length }))
    );
    root.appendChild(header);

    if (!clusters.length) {
      const empty = el('div', 'empty-canvas');
      empty.appendChild(el('p', '', t('discover.empty')));
      root.appendChild(empty);
      return;
    }

    for (const cl of clusters) {
      const card = el('article', 'discover-card');
      const head = el('div', 'discover-head');
      head.appendChild(el('strong', '', t('discover.card_title', { id: cl.cluster_id.slice(-4) })));
      head.appendChild(
        el(
          'span',
          'discover-meta',
          t('discover.card_meta', { count: cl.sample_count, consistency: cl.consistency })
        )
      );
      card.appendChild(head);

      for (const rep of cl.representatives || []) {
        const sRow = el('div', 'discover-sample');
        const sText = el('span', '', `${rep.recorded_date} · “${rep.text}”`);
        const pBtn = el('button', 'play-line-btn');
        pBtn.type = 'button';
        pBtn.setAttribute('aria-label', t('discover.play_aria', { date: rep.recorded_date }));
        const ic = el('span', '', t('discover.play_btn'));
        ic.setAttribute('aria-hidden', 'true');
        pBtn.appendChild(ic);
        pBtn.addEventListener('click', () => {
          playAudioSnippet(
            rep.memory_id,
            rep.start_sec,
            t('discover.play_label', { date: rep.recorded_date }),
            sRow
          );
        });
        sRow.append(sText, pBtn);
        card.appendChild(sRow);
      }

      const form = el('form', 'discover-form');
      const inputId = `disc-name-${cl.cluster_id}`;
      const lbl = el('label', '', t('discover.name_label'));
      lbl.setAttribute('for', inputId);
      const inp = el('input');
      inp.id = inputId;
      inp.type = 'text';
      inp.required = true;
      inp.placeholder = t('discover.name_placeholder');
      const submitBtn = el('button', '', t('discover.enroll_btn'));
      submitBtn.type = 'submit';
      const skipBtn = el('button', 'secondary', t('discover.skip_btn'));
      skipBtn.type = 'button';
      skipBtn.addEventListener('click', () => {
        hiddenIds.add(cl.cluster_id);
        sessionStorage.setItem('hab_dismissed_clusters', JSON.stringify([...hiddenIds]));
        void loadDiscoverView();
      });
      form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const nameVal = inp.value.trim();
        if (!nameVal) return;
        submitBtn.disabled = true;
        submitBtn.textContent = t('discover.enrolling');
        try {
          const res = await postJson<{
            speaker: string;
            used_samples: number;
            relabeled_memories: number;
          }>('/api/speakers/discover/enroll', {
            name: nameVal,
            sample_ids: cl.sample_ids,
            relabel: true,
          });
          showToast(
            t('discover.enroll_ok', {
              speaker: res.speaker,
              samples: res.used_samples,
              relabeled: res.relabeled_memories,
            })
          );
          await handlers.loadStats();
          await loadDiscoverView();
        } catch (err) {
          showToast(t('discover.enroll_err', { error: errMessage(err) }));
          submitBtn.disabled = false;
          submitBtn.textContent = t('discover.enroll_btn');
        }
      });
      form.append(lbl, inp, submitBtn, skipBtn);
      card.appendChild(form);
      root.appendChild(card);
    }
  } catch (err) {
    root.replaceChildren(el('div', 'empty-canvas', t('discover.load_err', { error: errMessage(err) })));
  }
}
