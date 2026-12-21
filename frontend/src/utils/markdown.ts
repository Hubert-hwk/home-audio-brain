import { t } from '../state';
import { el } from './dom';

export function appendInlineMd(parent: HTMLElement, text: string): void {
  const regex = /(\*\*[^*]+\*\*|`[^`]+`|\[\[[^\]]+\]\])/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(text)) !== null) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith('**')) parent.appendChild(el('strong', '', tok.slice(2, -2)));
    else if (tok.startsWith('`')) parent.appendChild(el('code', '', tok.slice(1, -1)));
    else if (tok.startsWith('[[')) parent.appendChild(el('code', '', tok.slice(2, -2)));
    last = regex.lastIndex;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}

export function renderSafeMarkdown(mdText: string): HTMLDivElement {
  const wrap = el('div', 'md-prose');
  const lines = String(mdText || '').split(/\r?\n/);
  let i = 0;
  while (i < lines.length) {
    const line = (lines[i] ?? '').trim();
    if (!line) {
      i++;
      continue;
    }

    if (line.startsWith('```')) {
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !(lines[i] ?? '').trim().startsWith('```')) {
        codeLines.push(lines[i] ?? '');
        i++;
      }
      if (i < lines.length && (lines[i] ?? '').trim().startsWith('```')) i++;
      const pre = el('pre');
      pre.appendChild(el('code', '', codeLines.join('\n')));
      if (codeLines.length > 6) {
        const det = el('details', 'md-fold');
        det.appendChild(el('summary', '', t('md.expand_code', { count: codeLines.length })));
        det.appendChild(pre);
        wrap.appendChild(det);
      } else {
        wrap.appendChild(pre);
      }
      continue;
    }

    if (/^[-*_]{3,}$/.test(line)) {
      wrap.appendChild(el('hr'));
      i++;
      continue;
    }

    if (line.startsWith('>')) {
      const bq = el('blockquote');
      const bqLines: string[] = [];
      while (i < lines.length && (lines[i] ?? '').trim().startsWith('>')) {
        bqLines.push((lines[i] ?? '').trim().replace(/^>\s?/, ''));
        i++;
      }
      appendInlineMd(bq, bqLines.join(' '));
      wrap.appendChild(bq);
      continue;
    }

    const nextLine = (lines[i + 1] ?? '').trim();
    if (
      line.startsWith('|') &&
      i + 1 < lines.length &&
      nextLine.startsWith('|') &&
      nextLine.includes('---')
    ) {
      const table = el('table');
      const thead = el('thead');
      const trH = el('tr');
      line.split('|').slice(1, -1).forEach((c) => trH.appendChild(el('th', '', c.trim())));
      thead.appendChild(trH);
      table.appendChild(thead);
      const tbody = el('tbody');
      i += 2;
      while (i < lines.length && (lines[i] ?? '').trim().startsWith('|')) {
        const tr = el('tr');
        (lines[i] ?? '').trim().split('|').slice(1, -1).forEach((c) => {
          const td = el('td');
          appendInlineMd(td, c.trim());
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
        i++;
      }
      table.appendChild(tbody);
      wrap.appendChild(table);
      continue;
    }

    const hm = line.match(/^(#{1,3})\s+(.*)$/);
    if (hm && hm[1]) {
      const level = hm[1].length as 1 | 2 | 3;
      const tag = (`h${level}` as 'h1' | 'h2' | 'h3');
      const h = el(tag);
      appendInlineMd(h, hm[2] ?? '');
      wrap.appendChild(h);
      i++;
      continue;
    }

    if (line.startsWith('- ') || line.startsWith('* ')) {
      const ul = el('ul');
      while (
        i < lines.length &&
        ((lines[i] ?? '').trim().startsWith('- ') || (lines[i] ?? '').trim().startsWith('* '))
      ) {
        const li = el('li');
        appendInlineMd(li, (lines[i] ?? '').trim().slice(2));
        ul.appendChild(li);
        i++;
      }
      wrap.appendChild(ul);
      continue;
    }

    if (/^\d+\.\s+/.test(line)) {
      const ol = el('ol');
      while (i < lines.length && /^\d+\.\s+/.test((lines[i] ?? '').trim())) {
        const li = el('li');
        appendInlineMd(li, (lines[i] ?? '').trim().replace(/^\d+\.\s+/, ''));
        ol.appendChild(li);
        i++;
      }
      wrap.appendChild(ol);
      continue;
    }

    const p = el('p');
    appendInlineMd(p, line);
    wrap.appendChild(p);
    i++;
  }
  return wrap;
}
