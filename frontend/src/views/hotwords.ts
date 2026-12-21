import { fetchJson, postJson } from '../api';
import { getHandlers } from '../router';
import { state, t, updateMobileContext } from '../state';
import type { HotwordBackfillResponse, HotwordsListResponse } from '../types';
import { el, errMessage, getDetailRoot, showToast } from '../utils/dom';

export async function loadHotwordsView(): Promise<void> {
  const handlers = getHandlers();
  updateMobileContext(t('nav.hotwords'));
  const root = getDetailRoot();
  root.replaceChildren(el('div', 'empty-canvas', t('hw.loading')));
  try {
    const data = await fetchJson<HotwordsListResponse>('/api/hotwords');
    const entries = data.entries || [];
    state.hotwordsCount = entries.length;
    handlers.renderSidebarNav();
    root.replaceChildren();

    const header = el('header', 'entry-header');
    header.appendChild(el('div', 'entry-kicker', t('hw.kicker')));
    header.appendChild(el('h1', 'entry-title', t('hw.title')));
    header.appendChild(el('div', 'entry-meta', t('hw.subtitle', { count: entries.length })));
    root.appendChild(header);

    // 1. 新增 / 编辑热词卡片
    const formCard = el('section', 'digest-card');
    const formTitle = el('h3', '', t('hw.form_add_title'));
    formTitle.id = 'hwFormHeading';
    formCard.appendChild(formTitle);

    const form = el('form', 'hw-form');
    form.setAttribute('aria-labelledby', 'hwFormHeading');
    let editingMode = false;

    const fCanon = el('div', 'hw-field');
    const lblCanon = el('label', '', t('hw.canon_label'));
    lblCanon.setAttribute('for', 'hwCanonInput');
    const inpCanon = el('input');
    inpCanon.type = 'text';
    inpCanon.id = 'hwCanonInput';
    inpCanon.name = 'canonical';
    inpCanon.required = true;
    inpCanon.autocomplete = 'off';
    inpCanon.placeholder = t('hw.canon_placeholder');
    fCanon.append(lblCanon, inpCanon);

    const fAlias = el('div', 'hw-field');
    const lblAlias = el('label', '', t('hw.alias_label'));
    lblAlias.setAttribute('for', 'hwAliasInput');
    const inpAlias = el('input');
    inpAlias.type = 'text';
    inpAlias.id = 'hwAliasInput';
    inpAlias.name = 'aliases';
    inpAlias.autocomplete = 'off';
    inpAlias.placeholder = t('hw.alias_placeholder');
    fAlias.append(lblAlias, inpAlias);

    const actRow = el('div', 'hw-actions');
    const saveBtn = el('button', 'btn-primary', t('hw.save_btn'));
    saveBtn.type = 'submit';
    const cancelEditBtn = el('button', 'btn-ghost', t('hw.cancel_edit'));
    cancelEditBtn.type = 'button';
    cancelEditBtn.style.display = 'none';

    cancelEditBtn.addEventListener('click', () => {
      editingMode = false;
      inpCanon.readOnly = false;
      inpCanon.value = '';
      inpAlias.value = '';
      formTitle.textContent = t('hw.form_add_title');
      cancelEditBtn.style.display = 'none';
    });

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const canonVal = inpCanon.value.trim();
      if (!canonVal) return;
      saveBtn.disabled = true;
      try {
        await postJson('/api/hotwords', {
          canonical: canonVal,
          aliases: inpAlias.value.trim(),
          replace_aliases: editingMode,
        });
        showToast(t('hw.saved_toast', { canon: canonVal }));
        await loadHotwordsView();
      } catch (err) {
        showToast(t('hw.err_toast', { error: errMessage(err) }));
        saveBtn.disabled = false;
      }
    });

    actRow.append(saveBtn, cancelEditBtn);
    form.append(fCanon, fAlias, actRow);
    formCard.appendChild(form);
    root.appendChild(formCard);

    // 2. 历史记忆与日记一键纠偏
    const bfCard = el('section', 'digest-card');
    bfCard.appendChild(el('h3', '', t('hw.backfill_title')));
    bfCard.appendChild(el('p', 'modal-sub', t('hw.backfill_desc')));
    const bfActions = el('div', 'hw-actions');
    const previewBtn = el('button', 'btn-ghost', t('hw.preview_btn'));
    previewBtn.type = 'button';
    const applyBtn = el('button', 'btn-primary', '');
    applyBtn.type = 'button';
    applyBtn.style.display = 'none';
    const previewOut = el('div', '');
    previewOut.setAttribute('role', 'status');
    previewOut.setAttribute('aria-live', 'polite');

    previewBtn.addEventListener('click', async () => {
      previewBtn.disabled = true;
      previewBtn.textContent = t('hw.previewing');
      previewOut.replaceChildren();
      applyBtn.style.display = 'none';
      try {
        const rep = await postJson<HotwordBackfillResponse>('/api/hotwords/apply-history', {
          dry_run: true,
        });
        if (!rep.total_replacements) {
          const cleanMsg = el(
            'div',
            'discover-meta',
            t('hw.preview_clean', { scanned: rep.scanned_memories })
          );
          cleanMsg.style.marginTop = '10px';
          previewOut.appendChild(cleanMsg);
        } else {
          const sumMsg = el(
            'div',
            'discover-meta',
            t('hw.preview_summary', {
              scanned: rep.scanned_memories,
              affected: rep.affected_memories,
              hits: rep.total_replacements,
              commits: rep.commitments_updated,
              files: (rep.episode_files_updated || 0) + (rep.daily_files_updated || 0),
            })
          );
          sumMsg.style.marginTop = '10px';
          previewOut.appendChild(sumMsg);

          const diffList = el('div', 'hw-diff-list');
          for (const p of rep.previews || []) {
            const dRow = el('div', 'hw-diff-row');
            dRow.append(
              el('div', 'discover-meta', `${p.recorded_date} · ${p.source_name} (${p.replacements})`),
              el('div', 'hw-diff-before', `− ${p.sample_before}`),
              el('div', 'hw-diff-after', `+ ${p.sample_after}`)
            );
            diffList.appendChild(dRow);
          }
          previewOut.appendChild(diffList);
          applyBtn.textContent = t('hw.apply_btn', { hits: rep.total_replacements });
          applyBtn.style.display = 'inline-block';
        }
      } catch (err) {
        showToast(t('hw.err_toast', { error: errMessage(err) }));
      } finally {
        previewBtn.disabled = false;
        previewBtn.textContent = t('hw.preview_btn');
      }
    });

    applyBtn.addEventListener('click', async () => {
      applyBtn.disabled = true;
      applyBtn.textContent = t('hw.applying');
      try {
        const rep = await postJson<HotwordBackfillResponse>('/api/hotwords/apply-history', {
          dry_run: false,
        });
        showToast(
          t('hw.apply_ok_toast', {
            hits: rep.total_replacements,
            affected: rep.affected_memories,
          })
        );
        applyBtn.style.display = 'none';
        previewOut.replaceChildren();
        await handlers.loadStats();
      } catch (err) {
        showToast(t('hw.err_toast', { error: errMessage(err) }));
      } finally {
        applyBtn.disabled = false;
      }
    });

    bfActions.append(previewBtn, applyBtn);
    bfCard.append(bfActions, previewOut);
    root.appendChild(bfCard);

    // 3. 当前热词表列表
    if (!entries.length) {
      const empty = el('div', 'empty-canvas');
      empty.appendChild(el('p', '', t('hw.empty')));
      root.appendChild(empty);
      return;
    }

    const list = el('div', 'hw-list');
    for (const entry of entries) {
      const row = el('article', 'hw-item');
      const main = el('div', 'hw-item-main');
      main.appendChild(el('span', 'hw-canon', entry.canonical));
      if (entry.aliases && entry.aliases.length) {
        for (const al of entry.aliases) {
          main.appendChild(el('span', 'hw-alias-pill', `← ${al}`));
        }
      } else {
        main.appendChild(el('span', 'discover-meta', t('hw.no_alias')));
      }

      const btns = el('div', 'hw-actions');
      const eBtn = el('button', 'play-line-btn', t('hw.edit_btn'));
      eBtn.type = 'button';
      eBtn.addEventListener('click', () => {
        editingMode = true;
        inpCanon.value = entry.canonical;
        inpCanon.readOnly = true;
        inpAlias.value = (entry.aliases || []).join(', ');
        formTitle.textContent = t('hw.form_edit_title', { canon: entry.canonical });
        cancelEditBtn.style.display = 'inline-block';
        inpAlias.focus();
      });

      const dBtn = el('button', 'play-line-btn', t('hw.delete_btn'));
      dBtn.type = 'button';
      dBtn.addEventListener('click', async () => {
        if (!window.confirm(t('hw.delete_confirm', { canon: entry.canonical }))) return;
        try {
          await fetchJson(`/api/hotwords?canonical=${encodeURIComponent(entry.canonical)}`, {
            method: 'DELETE',
          });
          showToast(t('hw.deleted_toast', { canon: entry.canonical }));
          await loadHotwordsView();
        } catch (err) {
          showToast(t('hw.err_toast', { error: errMessage(err) }));
        }
      });

      btns.append(eBtn, dBtn);
      row.append(main, btns);
      list.appendChild(row);
    }
    root.appendChild(list);
  } catch (err) {
    root.replaceChildren(el('div', 'empty-canvas', t('hw.err_toast', { error: errMessage(err) })));
  }
}
