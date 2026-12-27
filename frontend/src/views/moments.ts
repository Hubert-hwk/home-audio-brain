import { fetchJson, postJson } from '../api';
import { getHandlers } from '../router';
import { isIgnoredSpeaker, sceneLabel, sourceKindLabel, state, t } from '../state';
import type { CommitmentDto, MemoryItemDto } from '../types';
import { displaySpeaker, el, errMessage, fmtDuration, parseTsToSec, showToast } from '../utils/dom';
import { playAudioSnippet } from './audio';
import { openAssignModal, openQuickHotwordModal } from './modals';

export function renderDialogueLines(transcript: string, memoryId?: number): HTMLDivElement {
  const box = el('div', 'dialogue-lines');
  const lines = String(transcript || '').split(/\r?\n/).filter((l) => l.trim());
  let ambientBuffer: HTMLDivElement[] = [];

  const flushAmbient = (): void => {
    if (!ambientBuffer.length) return;
    const fold = el('details', 'd-ambient-fold');
    const sum = el(
      'summary',
      'd-ambient-summary',
      t('moment.ambient_folded', { count: ambientBuffer.length })
    );
    const list = el('div', 'd-ambient-list');
    for (const r of ambientBuffer) {
      list.appendChild(r);
    }
    fold.append(sum, list);
    box.appendChild(fold);
    ambientBuffer = [];
  };

  for (const raw of lines) {
    const m = raw.match(/^\[([^\]]+)\]\s+\[([^\]]+)\]\s*(.*)$/);
    const row = el('div', 'd-line');
    let lineIgnored = false;
    if (m) {
      const ts = m[1] ?? '';
      const spk = m[2] ?? '';
      const txt = m[3] ?? '';
      lineIgnored = isIgnoredSpeaker(spk);
      const isOwner = spk === '我' || spk === '我本人' || spk === 'Me' || spk === '自分';
      const isPartner =
        !isOwner && !lineIgnored && !spk.startsWith('Speaker_') && spk !== 'Misc_Other';
      const shownSpk = displaySpeaker(spk);
      const who = el('div', isOwner ? 'd-who owner' : isPartner ? 'd-who partner' : 'd-who', shownSpk);
      if (memoryId) {
        who.title = t('moment.assign_speaker_hint');
        who.addEventListener('click', () => openAssignModal(memoryId, spk));
      }
      row.appendChild(who);
      const textWrap = el('div', 'd-text');
      textWrap.appendChild(document.createTextNode(txt));
      textWrap.appendChild(el('span', 'd-ts', ts));
      if (memoryId) {
        const playBtn = el('button', 'play-line-btn');
        playBtn.type = 'button';
        playBtn.setAttribute('aria-label', t('moment.play_line_aria', { ts }));
        const icon = el('span', '', '▶');
        icon.setAttribute('aria-hidden', 'true');
        playBtn.appendChild(icon);
        playBtn.addEventListener('click', () => {
          playAudioSnippet(memoryId, parseTsToSec(ts), `${ts} · ${spk}`, row);
        });
        textWrap.appendChild(playBtn);

        const hwBtn = el('button', 'play-line-btn');
        hwBtn.type = 'button';
        hwBtn.setAttribute('aria-label', t('hw.quick_btn_aria'));
        hwBtn.title = t('hw.quick_btn_aria');
        const hwIcon = el('span', '', '✎');
        hwIcon.setAttribute('aria-hidden', 'true');
        hwBtn.appendChild(hwIcon);
        hwBtn.addEventListener('click', () => {
          const selected = (window.getSelection?.()?.toString().trim()) || '';
          openQuickHotwordModal(selected, txt);
        });
        textWrap.appendChild(hwBtn);
      }
      row.appendChild(textWrap);
    } else {
      row.appendChild(el('div', 'd-who', ''));
      row.appendChild(el('div', 'd-text', raw));
    }
    if (lineIgnored) {
      ambientBuffer.push(row);
    } else {
      flushAmbient();
      box.appendChild(row);
    }
  }
  flushAmbient();
  return box;
}

export function renderMomentRow(item: MemoryItemDto, showDate = false): HTMLElement {
  const row = el('article', 'moment-row');
  const timeText = showDate ? item.date.slice(5) : item.time.slice(0, 5);
  const timeEl = el('div', showDate ? 'moment-time clickable' : 'moment-time', timeText);
  if (showDate) {
    timeEl.title = t('moment.jump_date', { date: item.date });
    timeEl.addEventListener('click', async () => {
      state.activeScene = '';
      state.activeSpeaker = '';
      state.query = '';
      const searchInput = document.getElementById('searchInput') as HTMLInputElement | null;
      if (searchInput) searchInput.value = '';
      const handlers = getHandlers();
      handlers.renderSidebarNav();
      const ym = item.date.slice(0, 7);
      if (ym !== state.currentMonth) await handlers.loadCalendar(ym);
      await handlers.selectDay(item.date);
    });
  }
  row.appendChild(timeEl);

  const body = el('div');
  body.style.minWidth = '0';
  const head = el('div', 'moment-head');
  head.appendChild(el('span', `scene-tag ${item.scene}`, sceneLabel(item.scene)));
  if (item.source_kind && item.source_kind !== 'file_import') {
    head.appendChild(
      el('span', 'scene-tag', sourceKindLabel(item.source_kind, item.source_kind_label))
    );
  }
  head.appendChild(el('span', 'moment-dur', fmtDuration(item.duration_sec)));
  const humanSpks = (item.speakers || []).filter((s) => !isIgnoredSpeaker(s)).map(displaySpeaker);
  if (humanSpks.length) {
    const sep = state.lang === 'en' ? ', ' : '、';
    head.appendChild(el('span', 'moment-dur', `· ${humanSpks.join(sep)}`));
  }
  const delBtn = el('button', 'moment-del', t('moment.wipe_btn'));
  delBtn.type = 'button';
  delBtn.title = t('moment.wipe_title');
  delBtn.addEventListener('click', async () => {
    if (!window.confirm(t('moment.wipe_confirm', { source: item.source_name }))) return;
    try {
      await fetchJson(`/api/memory/${item.id}`, { method: 'DELETE' });
      showToast(t('moment.wipe_ok'));
      const handlers = getHandlers();
      await handlers.loadStats();
      await handlers.loadHealth();
      await handlers.refreshActiveView();
    } catch (err) {
      showToast(t('moment.wipe_err', { error: errMessage(err) }));
    }
  });
  head.appendChild(delBtn);
  body.appendChild(head);

  if (item.summary) body.appendChild(el('p', 'moment-summary', item.summary));

  if (item.transcript) {
    const det = el('details', 'dialogue');
    const lineCount = item.transcript.split(/\r?\n/).filter(Boolean).length;
    det.appendChild(el('summary', '', t('moment.expand_transcript', { count: lineCount })));
    det.appendChild(renderDialogueLines(item.transcript, item.id));
    body.appendChild(det);
  }

  row.appendChild(body);
  return row;
}

export function renderCommitmentCard(
  c: CommitmentDto,
  onChanged?: () => Promise<void>
): HTMLDivElement {
  const card = el('div', c.status === 'done' ? 'commit-card done' : 'commit-card');
  const chk = el('input', 'commit-check');
  chk.type = 'checkbox';
  chk.checked = c.status === 'done';
  chk.addEventListener('change', async () => {
    await postJson(`/api/commitments/${c.id}/status`, {
      status: chk.checked ? 'done' : 'open',
    });
    await getHandlers().loadStats();
    if (onChanged) await onChanged();
  });
  card.appendChild(chk);

  const main = el('div', 'commit-main');
  main.appendChild(el('div', 'commit-text', c.content));
  const meta = el('div', 'commit-meta');
  meta.appendChild(el('span', '', t('commit.owner', { name: displaySpeaker(c.owner) })));
  if (c.counterparty) meta.appendChild(el('span', '', t('commit.counterparty', { name: displaySpeaker(c.counterparty) })));
  if (c.due_date || c.due_hint) {
    meta.appendChild(el('span', '', t('commit.due', { due: c.due_date || c.due_hint || '' })));
  }
  if (c.recorded_date) meta.appendChild(el('span', '', t('commit.source', { date: c.recorded_date })));
  main.appendChild(meta);
  card.appendChild(main);

  if (c.status !== 'dismissed') {
    const dis = el('button', 'commit-dismiss', t('commit.dismiss'));
    dis.type = 'button';
    dis.addEventListener('click', async () => {
      await postJson(`/api/commitments/${c.id}/status`, { status: 'dismissed' });
      await getHandlers().loadStats();
      if (onChanged) await onChanged();
    });
    card.appendChild(dis);
  }
  return card;
}
