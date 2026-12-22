import { fetchJson, postJson } from '../api';
import { getHandlers } from '../router';
import { formatWeekdayShort, moodLabel, state, t, updateMobileContext } from '../state';
import type { DigestResponse } from '../types';
import { displaySpeaker, el, errMessage, fmtDuration, getDetailRoot, personDotClass } from '../utils/dom';
import { playAudioSnippet } from './audio';
import { makeHeaderActions } from './modals';

export async function loadDigestView(mode = 'week:current'): Promise<void> {
  const handlers = getHandlers();
  state.digestMode = mode;
  updateMobileContext(t('nav.digest'));
  const root = getDetailRoot();
  root.replaceChildren(el('div', 'empty-canvas', t('digest.loading')));

  const qs = mode.startsWith('days:')
    ? `days=${encodeURIComponent(mode.slice(5))}`
    : `week=${encodeURIComponent(mode.slice(5))}`;

  try {
    const d = await fetchJson<DigestResponse>(`/api/digest?${qs}`);
    root.replaceChildren();

    const periodLabel = mode.startsWith('days:')
      ? t('digest.period_days', { days: mode.slice(5) })
      : d.period.label;

    const header = el('header', 'entry-header');
    header.appendChild(el('div', 'entry-kicker', `${d.period.start_date} ~ ${d.period.end_date}`));
    const titleRow = el('div', 'entry-title-row');
    titleRow.append(
      el('h1', 'entry-title', t('digest.title', { label: periodLabel })),
      makeHeaderActions({ date_from: d.period.start_date, date_to: d.period.end_date })
    );
    header.appendChild(titleRow);
    root.appendChild(header);

    const tabs = el('div', 'digest-tabs');
    const modes = [
      { id: 'week:current', label: t('digest.tab_current') },
      { id: 'week:last', label: t('digest.tab_last') },
      { id: 'days:14', label: t('digest.tab_14d') },
      { id: 'days:30', label: t('digest.tab_30d') },
    ];
    for (const m of modes) {
      const tBtn = el('button', mode === m.id ? 'digest-tab active' : 'digest-tab', m.label);
      tBtn.type = 'button';
      tBtn.addEventListener('click', () => {
        void loadDigestView(m.id);
      });
      tabs.appendChild(tBtn);
    }
    root.appendChild(tabs);

    const ov = d.overview;
    const moodOv = d.mood.overall;
    const kpis = el('div', 'kpi-grid');
    const kpiRows: Array<[string, string]> = [
      [t('digest.kpi_episodes'), t('digest.kpi_episodes_val', { count: ov.total_memories })],
      [
        t('digest.kpi_days'),
        t('digest.kpi_days_val', { active: ov.active_days, span: d.period.span_days }),
      ],
      [t('digest.kpi_duration'), fmtDuration(ov.total_duration_sec)],
      [t('digest.kpi_mood'), `${moodOv.dominant_emoji} ${moodLabel(moodOv.dominant)}`],
    ];
    for (const [lbl, val] of kpiRows) {
      const kc = el('div', 'kpi-card');
      kc.append(el('div', 'kpi-label', lbl), el('div', 'kpi-val', val));
      kpis.appendChild(kc);
    }
    root.appendChild(kpis);

    // 1. 情绪光谱 + 每日情绪 + 高光试听
    const moodCard = el('section', 'digest-card');
    moodCard.appendChild(el('h3', '', t('digest.mood_title')));
    const ratios = moodOv.ratios || {};
    const bar = el('div', 'mood-bar');
    for (const key of ['happy', 'calm', 'sad', 'tense']) {
      const pct = Math.round((ratios[key] || 0) * 100);
      if (pct > 0) {
        const seg = el('div', `mood-seg ${key}`);
        seg.style.width = `${pct}%`;
        bar.appendChild(seg);
      }
    }
    moodCard.appendChild(bar);
    const leg = el('div', 'mood-legend');
    const palette: Array<[string, string]> = [
      ['happy', '#d49a5a'],
      ['calm', '#6b8f7a'],
      ['sad', '#6c859e'],
      ['tense', '#b85d43'],
    ];
    for (const [k, color] of palette) {
      const item = el('span', '');
      const dot = el('span', 'mood-dot');
      dot.style.background = color;
      item.append(
        dot,
        document.createTextNode(`${moodLabel(k)} ${Math.round((ratios[k] || 0) * 100)}%`)
      );
      leg.appendChild(item);
    }
    moodCard.appendChild(leg);

    if ((d.daily_breakdown || []).length <= 14) {
      const strip = el('div', 'daily-mood-strip');
      for (const dayRow of d.daily_breakdown || []) {
        const cell = el('button', 'daily-mood-cell');
        cell.type = 'button';
        cell.append(
          el('div', '', `${dayRow.date.slice(5)} ${formatWeekdayShort(dayRow.date)}`),
          el(
            'div',
            '',
            dayRow.count > 0
              ? `${dayRow.mood.dominant_emoji} ${moodLabel(dayRow.mood.dominant)}`
              : t('digest.no_record')
          ),
          el(
            'div',
            'discover-meta',
            dayRow.count > 0 ? t('digest.kpi_episodes_val', { count: dayRow.count }) : ''
          )
        );
        cell.addEventListener('click', () => {
          state.activeView = 'day';
          handlers.renderSidebarNav();
          void handlers.selectDay(dayRow.date);
        });
        strip.appendChild(cell);
      }
      moodCard.appendChild(strip);
    }

    const highlights = d.mood.highlights || [];
    if (highlights.length) {
      const hlWrap = el('div', '');
      hlWrap.style.marginTop = '12px';
      for (const h of highlights) {
        const hRow = el('div', 'discover-sample');
        const left = el('span', '');
        const mText = moodLabel(h.mood);
        left.append(
          el('span', `mood-pill ${h.mood}`, mText),
          document.createTextNode(` ${h.recorded_date} ${h.timestamp} [${displaySpeaker(h.speaker)}] “${h.text}”`)
        );
        const pBtn = el('button', 'play-line-btn');
        pBtn.type = 'button';
        pBtn.setAttribute(
          'aria-label',
          t('digest.highlight_play_aria', { date: h.recorded_date, ts: h.timestamp })
        );
        const ic = el('span', '', '▶');
        ic.setAttribute('aria-hidden', 'true');
        pBtn.appendChild(ic);
        pBtn.addEventListener('click', () => {
          playAudioSnippet(
            h.memory_id,
            h.start_sec,
            t('digest.highlight_label', { date: h.recorded_date, mood: mText }),
            hRow
          );
        });
        hRow.append(left, pBtn);
        hlWrap.appendChild(hRow);
      }
      moodCard.appendChild(hlWrap);
    }
    moodCard.appendChild(el('div', 'discover-meta', t('digest.mood_note')));
    root.appendChild(moodCard);

    // 2. 承诺拖延雷达
    const radar = d.commitment_radar;
    const radarCard = el('section', 'digest-card');
    radarCard.appendChild(
      el(
        'h3',
        '',
        t('digest.radar_title', {
          open: radar.open_total,
          overdue: radar.overdue_count,
          aging: radar.aging_count,
        })
      )
    );
    const urgent = [...(radar.overdue || []), ...(radar.aging || [])];
    if (!urgent.length) {
      radarCard.appendChild(
        el(
          'div',
          'discover-meta',
          t('digest.radar_clean', {
            stale: radar.stale_threshold_days,
            done: radar.done_in_period,
          })
        )
      );
    } else {
      for (const c of urgent.slice(0, 12)) {
        const rRow = el('div', 'radar-item');
        const left = el('div', '');
        left.style.minWidth = '0';
        const overdueDays = c.overdue_days ?? 0;
        const badge =
          overdueDays > 0
            ? el('span', 'radar-badge overdue', t('digest.badge_overdue', { days: overdueDays }))
            : el('span', 'radar-badge aging', t('digest.badge_aging', { days: c.age_days ?? 0 }));
        left.append(badge, document.createTextNode(` [${displaySpeaker(c.owner)}] ${c.content}`));
        const actions = el('div', '');
        actions.style.display = 'flex';
        actions.style.gap = '6px';
        actions.style.flexShrink = '0';
        const actPairs: Array<[string, string]> = [
          ['done', t('commit.done_btn')],
          ['dismissed', t('commit.dismiss')],
        ];
        for (const [st, txt] of actPairs) {
          const ab = el('button', 'play-line-btn', txt);
          ab.type = 'button';
          ab.addEventListener('click', async () => {
            await postJson(`/api/commitments/${c.id}/status`, { status: st });
            await handlers.loadStats();
            await loadDigestView(mode);
          });
          actions.appendChild(ab);
        }
        rRow.append(left, actions);
        radarCard.appendChild(rRow);
      }
    }
    root.appendChild(radarCard);

    // 3. 24 小时语音节律
    const rhythmCard = el('section', 'digest-card');
    const peakHourStr = ov.peak_hour !== null ? String(ov.peak_hour).padStart(2, '0') : '';
    rhythmCard.appendChild(
      el(
        'h3',
        '',
        ov.peak_hour !== null
          ? t('digest.rhythm_title_peak', { hour: peakHourStr })
          : t('digest.rhythm_title')
      )
    );
    const bars = el('div', 'rhythm-bars');
    const maxMin = Math.max(1, ...(d.hourly_rhythm || []).map((x) => x.minutes));
    for (const h of d.hourly_rhythm || []) {
      const col = el('div', 'rhythm-col');
      col.title = t('digest.rhythm_col_title', {
        hour: String(h.hour).padStart(2, '0'),
        count: h.count,
        minutes: h.minutes,
      });
      const b = el('div', 'rhythm-bar');
      b.style.height = `${Math.max(3, Math.round((h.minutes / maxMin) * 64))}px`;
      if (h.count === 0) b.style.opacity = '0.12';
      col.append(b, el('span', 'rhythm-lbl', h.hour % 4 === 0 ? String(h.hour) : ''));
      bars.appendChild(col);
    }
    rhythmCard.appendChild(bars);
    root.appendChild(rhythmCard);

    // 4. 人物互动脉搏
    if ((d.people_pulse || []).length) {
      const pCard = el('section', 'digest-card');
      pCard.appendChild(el('h3', '', t('digest.people_title')));
      const strip = el('div', 'people-strip');
      for (const p of d.people_pulse || []) {
        const tag = el('button', 'person-tag clickable');
        tag.type = 'button';
        tag.append(
          el('span', personDotClass(p.name)),
          document.createTextNode(
            t('digest.person_chip', {
              name: displaySpeaker(p.name),
              episodes: p.episodes,
              days: p.active_days,
            })
          )
        );
        tag.addEventListener('click', () => {
          state.activeSpeaker = p.name;
          state.activeView = 'person';
          handlers.renderSidebarNav();
          void handlers.loadPersonView(p.name);
        });
        strip.appendChild(tag);
      }
      pCard.appendChild(strip);
      root.appendChild(pCard);
    }
  } catch (err) {
    root.replaceChildren(
      el('div', 'empty-canvas', t('digest.load_err', { error: errMessage(err) }))
    );
  }
}
