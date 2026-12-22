import { fetchJson, getAuthToken, postJson } from '../api';
import { getHandlers } from '../router';
import { state, t } from '../state';
import type {
  ContextPackResponse,
  ExportResponse,
  HealthResponse,
  HotwordSaveResponse,
  PackScope,
} from '../types';
import { el, errMessage, showToast } from '../utils/dom';

let assignTarget: { memoryId: number; oldLabel: string } | null = null;
let currentPackScope: PackScope = {};
let packReqSeq = 0;
let packReturnFocusEl: HTMLElement | null = null;
let currentExportScope: PackScope = {};
let exportReqSeq = 0;
let lastExportFilename = 'voice-export.md';
let exportTermsDebounce: number | null = null;

export function openAssignModal(memoryId: number, oldLabel: string): void {
  assignTarget = { memoryId, oldLabel };
  const sub = document.getElementById('assignSub');
  if (sub) sub.textContent = t('assign.sub', { old: oldLabel });
  const input = document.getElementById('assignInput') as HTMLInputElement | null;
  if (input) {
    input.value =
      oldLabel.startsWith('UNKNOWN') || oldLabel.startsWith('Speaker_') ? '' : oldLabel;
  }
  const chips = document.getElementById('assignChips');
  if (chips) {
    chips.replaceChildren();
    const candidates = ['我', ...((state.stats && state.stats.known_speakers) || [])]
      .filter(
        (v, idx, arr) =>
          Boolean(v) &&
          !v.startsWith('UNKNOWN') &&
          !v.startsWith('Speaker_') &&
          arr.indexOf(v) === idx
      )
      .slice(0, 10);
    for (const name of candidates) {
      const b = el('button', 'pill-btn', name);
      b.type = 'button';
      b.addEventListener('click', () => {
        if (input) input.value = name;
      });
      chips.appendChild(b);
    }
  }
  document.getElementById('assignModal')?.classList.add('open');
  input?.focus();
}

export function openQuickHotwordModal(selectedTypo = '', lineContext = ''): void {
  const modal = document.getElementById('hotwordModal');
  const aliasInp = document.getElementById('hwQuickAlias') as HTMLInputElement | null;
  const canonInp = document.getElementById('hwQuickCanon') as HTMLInputElement | null;
  const ctxEl = document.getElementById('hwModalContext');
  if (!modal || !aliasInp || !canonInp) return;
  const cleanSel = (selectedTypo.length <= 40 ? selectedTypo : '').replace(/[\r\n=]/g, '').trim();
  aliasInp.value = cleanSel;
  canonInp.value = '';
  if (ctxEl) ctxEl.textContent = lineContext ? `“${lineContext.slice(0, 90)}”` : '';
  modal.classList.add('open');
  if (cleanSel) canonInp.focus();
  else aliasInp.focus();
}

export function makeContextPackButton(scope: PackScope): HTMLButtonElement {
  const btn = el('button', 'pill-btn pack-trigger-btn', t('pack.btn'));
  btn.type = 'button';
  btn.title = t('pack.btn_title');
  btn.addEventListener('click', () => openContextPackModal(scope));
  return btn;
}

export function makeExportButton(scope: PackScope): HTMLButtonElement {
  const btn = el('button', 'pill-btn pack-trigger-btn', t('export.btn'));
  btn.type = 'button';
  btn.title = t('export.btn_title');
  btn.addEventListener('click', () => openExportModal(scope));
  return btn;
}

export function makeHeaderActions(scope: PackScope): HTMLDivElement {
  const wrap = el('div', 'header-actions');
  wrap.append(makeContextPackButton(scope), makeExportButton(scope));
  return wrap;
}

function appendScopeParams(params: URLSearchParams, scope: PackScope): void {
  const entries: Array<[string, string | number | undefined]> = [
    ['q', scope.q],
    ['person', scope.person],
    ['scene', scope.scene],
    ['date', scope.date],
    ['date_from', scope.date_from],
    ['date_to', scope.date_to],
    ['days', scope.days],
  ];
  for (const [key, val] of entries) {
    if (val !== undefined && String(val).trim() !== '') {
      params.set(key, String(val).trim());
    }
  }
}

async function refreshContextPackPreview(): Promise<void> {
  const seq = ++packReqSeq;
  const fmtSel = document.getElementById('packFormatSelect') as HTMLSelectElement | null;
  const budSel = document.getElementById('packBudgetSelect') as HTMLSelectElement | null;
  const area = document.getElementById('packPreviewText') as HTMLTextAreaElement | null;
  const metaEl = document.getElementById('packMetaInfo');
  if (!area || !fmtSel || !budSel) return;

  area.value = t('pack.loading');
  if (metaEl) metaEl.textContent = '';

  const params = new URLSearchParams();
  params.set('format', fmtSel.value || 'markdown');
  params.set('max_tokens', budSel.value || '2400');
  appendScopeParams(params, currentPackScope);

  try {
    const data = await fetchJson<ContextPackResponse>(`/api/pack?${params.toString()}`);
    if (seq !== packReqSeq) return;
    area.value = data.rendered_text || '';
    if (metaEl) {
      let metaText = t('pack.meta', {
        used: data.estimated_tokens,
        max: data.max_tokens,
        episodes: data.episodes_count,
        commits: data.commitments_count,
      });
      if (data.redacted_private_memories > 0) {
        metaText += t('pack.meta_redacted', { count: data.redacted_private_memories });
      }
      metaEl.textContent = metaText;
    }
  } catch (err) {
    if (seq !== packReqSeq) return;
    area.value = '';
    if (metaEl) metaEl.textContent = t('pack.err', { error: errMessage(err) });
  }
}

export function openContextPackModal(scope: PackScope = {}): void {
  currentPackScope = { ...scope };
  packReturnFocusEl = document.activeElement as HTMLElement | null;
  const modal = document.getElementById('contextPackModal');
  const tip = document.getElementById('packCopyStatus');
  const copyBtn = document.getElementById('packCopyBtn');
  if (!modal) return;
  if (tip) {
    tip.textContent = '';
    tip.removeAttribute('data-visible');
    tip.removeAttribute('data-error');
  }
  copyBtn?.removeAttribute('data-copied');
  copyBtn?.removeAttribute('data-failed');
  modal.classList.add('open');
  copyBtn?.focus({ preventScroll: true });
  void refreshContextPackPreview();
}

export function closeContextPackModal(): void {
  const modal = document.getElementById('contextPackModal');
  if (!modal || !modal.classList.contains('open')) return;
  modal.classList.remove('open');
  packReturnFocusEl?.focus?.({ preventScroll: true });
  packReturnFocusEl = null;
}

function buildExportParams(download = false): URLSearchParams {
  const fmt = (document.getElementById('exportFormatSelect') as HTMLSelectElement | null)?.value;
  const redact = (document.getElementById('exportRedactChk') as HTMLInputElement | null)?.checked;
  const alias = (document.getElementById('exportAliasChk') as HTMLInputElement | null)?.checked;
  const summaryOnly = (
    document.getElementById('exportSummaryOnlyChk') as HTMLInputElement | null
  )?.checked;
  const terms = (
    (document.getElementById('exportTermsInput') as HTMLInputElement | null)?.value || ''
  ).trim();

  const params = new URLSearchParams();
  params.set('format', fmt || 'markdown');
  params.set('redact', redact ? '1' : '0');
  params.set('alias_speakers', alias ? '1' : '0');
  params.set('summary_only', summaryOnly ? '1' : '0');
  if (terms) params.set('redact_terms', terms);
  if (download) params.set('download', '1');
  params.set('lang', state.lang);
  appendScopeParams(params, currentExportScope);
  return params;
}

async function refreshExportPreview(): Promise<void> {
  const seq = ++exportReqSeq;
  const area = document.getElementById('exportPreviewText') as HTMLTextAreaElement | null;
  const metaEl = document.getElementById('exportMetaInfo');
  if (!area) return;
  area.value = t('export.loading');
  if (metaEl) metaEl.textContent = '';

  try {
    const data = await fetchJson<ExportResponse>(`/api/export?${buildExportParams(false).toString()}`);
    if (seq !== exportReqSeq) return;
    area.value = data.rendered_text || '';
    lastExportFilename = data.suggested_filename || 'voice-export.md';
    if (metaEl) {
      let metaText = t('export.meta', {
        episodes: data.episodes_count,
        commits: data.commitments_count,
        hits: data.total_redactions,
      });
      if (data.withheld_private_memories > 0) {
        metaText += t('export.meta_private', { count: data.withheld_private_memories });
      }
      metaEl.textContent = metaText;
    }
  } catch (err) {
    if (seq !== exportReqSeq) return;
    area.value = '';
    if (metaEl) metaEl.textContent = t('export.err', { error: errMessage(err) });
  }
}

export function openExportModal(scope: PackScope = {}): void {
  currentExportScope = { ...scope };
  const dialog = document.getElementById('exportModal') as HTMLDialogElement | null;
  if (!dialog) return;
  if (typeof dialog.showModal === 'function' && !dialog.open) {
    dialog.showModal();
  } else {
    dialog.setAttribute('open', '');
  }
  void refreshExportPreview();
}

export async function loadHealth(): Promise<HealthResponse | null> {
  try {
    const h = await fetchJson<HealthResponse>('/api/health');
    const dot = document.getElementById('healthDot');
    if (dot) dot.className = `health-dot ${h.status === 'healthy' ? '' : h.status}`.trim();
    return h;
  } catch {
    return null;
  }
}

export function bindModals(): void {
  // Assign speaker modal
  document.getElementById('assignCancel')?.addEventListener('click', () => {
    document.getElementById('assignModal')?.classList.remove('open');
  });
  document.getElementById('assignSave')?.addEventListener('click', async () => {
    if (!assignTarget) return;
    const newName = (
      (document.getElementById('assignInput') as HTMLInputElement | null)?.value || ''
    ).trim();
    if (!newName) return;
    const updateVp = Boolean(
      (document.getElementById('assignVoiceprint') as HTMLInputElement | null)?.checked
    );
    try {
      const res = await postJson<{ voiceprint_note?: string }>('/api/speakers/assign', {
        memory_id: assignTarget.memoryId,
        old_label: assignTarget.oldLabel,
        new_name: newName,
        update_voiceprint: updateVp,
      });
      document.getElementById('assignModal')?.classList.remove('open');
      showToast(
        res.voiceprint_note ||
          t('assign.toast_renamed', { old: assignTarget.oldLabel, name: newName })
      );
      await getHandlers().loadStats();
      await getHandlers().refreshActiveView();
    } catch (err) {
      showToast(t('assign.toast_err', { error: errMessage(err) }));
    }
  });

  // Context pack modal
  document.getElementById('packFormatSelect')?.addEventListener('change', () => {
    void refreshContextPackPreview();
  });
  document.getElementById('packBudgetSelect')?.addEventListener('change', () => {
    void refreshContextPackPreview();
  });
  document.getElementById('packCloseBtn')?.addEventListener('click', closeContextPackModal);
  document.getElementById('contextPackModal')?.addEventListener('click', (e) => {
    if ((e.target as HTMLElement | null)?.id === 'contextPackModal') closeContextPackModal();
  });

  // Export native <dialog>
  document.getElementById('exportFormatSelect')?.addEventListener('change', () => {
    void refreshExportPreview();
  });
  document.getElementById('exportRedactChk')?.addEventListener('change', () => {
    void refreshExportPreview();
  });
  document.getElementById('exportAliasChk')?.addEventListener('change', () => {
    void refreshExportPreview();
  });
  document.getElementById('exportSummaryOnlyChk')?.addEventListener('change', () => {
    void refreshExportPreview();
  });
  document.getElementById('exportTermsInput')?.addEventListener('input', () => {
    if (exportTermsDebounce !== null) window.clearTimeout(exportTermsDebounce);
    exportTermsDebounce = window.setTimeout(() => {
      void refreshExportPreview();
    }, 260);
  });
  document.getElementById('exportDownloadBtn')?.addEventListener('click', () => {
    const url = `/api/export?${buildExportParams(true).toString()}`;
    const a = document.createElement('a');
    a.href = url;
    a.download = lastExportFilename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    showToast(t('export.downloaded_toast', { file: lastExportFilename }));
  });
  document.getElementById('exportModal')?.addEventListener('close', (e) => {
    (e.currentTarget as HTMLDialogElement).returnValue = '';
  });

  // Progressive fallback for <dialog closedby="any">
  if (typeof HTMLDialogElement !== 'undefined' && !('closedBy' in HTMLDialogElement.prototype)) {
    const outside = (e: PointerEvent, dialog: HTMLDialogElement): boolean => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const node of document.querySelectorAll('dialog[closedby="any"]')) {
      const dialog = node as HTMLDialogElement;
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => {
        pressedOutside = outside(e, dialog);
      });
      dialog.addEventListener('pointerup', (e) => {
        if (pressedOutside && outside(e, dialog)) dialog.close();
      });
    }
  }

  // Quick hotword modal
  document.getElementById('hwQuickCancel')?.addEventListener('click', () => {
    document.getElementById('hotwordModal')?.classList.remove('open');
  });
  document.getElementById('hwQuickForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const aliasInp = document.getElementById('hwQuickAlias') as HTMLInputElement | null;
    const canonInp = document.getElementById('hwQuickCanon') as HTMLInputElement | null;
    const applyChk = document.getElementById('hwQuickApplyHistory') as HTMLInputElement | null;
    const submitBtn = document.getElementById('hwQuickSubmit') as HTMLButtonElement | null;
    const canon = (canonInp?.value || '').trim();
    if (!canon) return;
    if (submitBtn) submitBtn.disabled = true;
    try {
      const res = await postJson<HotwordSaveResponse>('/api/hotwords', {
        canonical: canon,
        aliases: (aliasInp?.value || '').trim(),
        replace_aliases: false,
        apply_history: Boolean(applyChk?.checked),
      });
      document.getElementById('hotwordModal')?.classList.remove('open');
      if (res.backfill && res.backfill.total_replacements > 0) {
        showToast(
          t('hw.apply_ok_toast', {
            hits: res.backfill.total_replacements,
            affected: res.backfill.affected_memories,
          })
        );
      } else {
        showToast(t('hw.saved_toast', { canon: res.entry.canonical }));
      }
      await getHandlers().refreshActiveView();
    } catch (err) {
      showToast(t('hw.err_toast', { error: errMessage(err) }));
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  // Health modal
  document.getElementById('healthBtn')?.addEventListener('click', async () => {
    const h = await loadHealth();
    const modal = document.getElementById('healthModal');
    const sub = document.getElementById('healthSub');
    const grid = document.getElementById('healthGrid');
    if (!modal || !sub || !grid) return;
    if (!h) {
      sub.textContent = t('health.unavailable');
      grid.replaceChildren();
    } else {
      sub.textContent =
        h.warnings && h.warnings.length
          ? h.warnings.join(' · ')
          : t('health.ok_sub', { last: h.memories.last_ingest_at || t('health.none') });
      grid.replaceChildren();
      const rows: Array<[string, string]> = [
        [t('health.queue_lbl'), `${h.queue.PENDING || 0} / ${h.queue.FAILED || 0}`],
        [t('health.vp_lbl'), t('health.vp_val', { count: h.voiceprints_count })],
        [t('health.vec_lbl'), `${h.memories.embedded}/${h.memories.total}`],
        [
          t('health.disk_lbl'),
          h.disk_free_gb.inbox !== null ? `${h.disk_free_gb.inbox} GB` : t('health.unknown'),
        ],
      ];
      for (const [lbl, val] of rows) {
        const card = el('div', 'stat-card');
        card.appendChild(el('div', 'stat-label', lbl));
        card.appendChild(el('div', 'stat-val', val));
        grid.appendChild(card);
      }
    }
    modal.classList.add('open');
  });
  document.getElementById('healthClose')?.addEventListener('click', () => {
    document.getElementById('healthModal')?.classList.remove('open');
  });

  // Upload modal
  document.getElementById('uploadBtn')?.addEventListener('click', () => {
    const statusEl = document.getElementById('uploadStatus');
    if (statusEl) statusEl.textContent = '';
    document.getElementById('uploadModal')?.classList.add('open');
  });
  document.getElementById('uploadCancel')?.addEventListener('click', () => {
    document.getElementById('uploadModal')?.classList.remove('open');
  });
  document.getElementById('uploadSubmit')?.addEventListener('click', async () => {
    const fileInput = document.getElementById('uploadFile') as HTMLInputElement | null;
    const statusEl = document.getElementById('uploadStatus');
    const file = fileInput?.files?.[0];
    if (!statusEl) return;
    if (!file) {
      statusEl.textContent = t('upload.pick_first');
      return;
    }
    statusEl.textContent = t('upload.uploading');
    try {
      const fd = new FormData();
      fd.append('file', file);
      const token = getAuthToken();
      const headers: Record<string, string> = token ? { 'X-Token': token } : {};
      const res = await fetch('/api/upload', { method: 'POST', body: fd, headers });
      const data = (await res.json()) as {
        error?: string;
        deduplicated?: boolean;
        filename?: string;
        task_id?: number | string;
      };
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      statusEl.textContent = data.deduplicated
        ? t('upload.dedup', { file: data.filename || '' })
        : t('upload.ok', { file: data.filename || '', id: data.task_id ?? '' });
      await loadHealth();
    } catch (err) {
      statusEl.textContent = t('upload.err', { error: errMessage(err) });
    }
  });
}
