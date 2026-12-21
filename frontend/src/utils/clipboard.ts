import { t } from '../state';

const copyTimers = new WeakMap<HTMLElement, number>();
let lastCopyLiveMsg = '';

export function legacyCopyText(text: string): boolean {
  const previousFocus = document.activeElement as HTMLElement | null;
  const field = Object.assign(document.createElement('textarea'), { value: text });
  field.setAttribute('readonly', '');
  field.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
  document.body.append(field);
  field.select();
  try {
    return document.execCommand('copy');
  } finally {
    field.remove();
    previousFocus?.focus?.({ preventScroll: true });
  }
}

export function reportCopyOutcome(button: HTMLElement, ok: boolean): void {
  const tip = document.getElementById('packCopyStatus');
  const prevTimer = copyTimers.get(button);
  if (prevTimer !== undefined) window.clearTimeout(prevTimer);
  button.removeAttribute('data-copied');
  button.removeAttribute('data-failed');
  let message = ok ? t('pack.copied') : t('pack.copy_failed');
  if (message === lastCopyLiveMsg) message += '\u00A0';
  lastCopyLiveMsg = message;
  if (tip) {
    tip.textContent = '';
    tip.removeAttribute('data-visible');
    tip.toggleAttribute('data-error', !ok);
  }
  void button.offsetWidth;
  button.setAttribute(ok ? 'data-copied' : 'data-failed', '');
  requestAnimationFrame(() => {
    if (tip) {
      tip.textContent = message;
      tip.setAttribute('data-visible', '');
    }
  });
  const nextTimer = window.setTimeout(() => {
    button.removeAttribute('data-copied');
    button.removeAttribute('data-failed');
    if (tip) {
      tip.removeAttribute('data-visible');
      tip.removeAttribute('data-error');
      tip.textContent = '';
    }
  }, 2200);
  copyTimers.set(button, nextTimer);
}

export async function copyFromTarget(button: HTMLElement, target: HTMLElement): Promise<void> {
  const isField = target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement;
  const text = isField ? target.value : target.innerText.trim();
  if (!text || text === t('pack.loading')) return;
  try {
    if (!navigator.clipboard || !navigator.clipboard.writeText) {
      throw new Error('Clipboard API unavailable');
    }
    await navigator.clipboard.writeText(text);
    reportCopyOutcome(button, true);
  } catch {
    const fallbackOk = legacyCopyText(text);
    if (!fallbackOk && target instanceof HTMLTextAreaElement) {
      target.select();
    }
    reportCopyOutcome(button, fallbackOk);
  }
}

export function bindCopyCommands(): void {
  if ('CommandEvent' in window) {
    document.addEventListener(
      'command',
      (rawEvent) => {
        const event = rawEvent as Event & {
          command?: string;
          source?: HTMLElement | null;
          target?: HTMLElement | null;
        };
        if (event.command && event.command.startsWith('--copy') && event.source && event.target) {
          void copyFromTarget(event.source, event.target);
        }
      },
      true
    );
  } else {
    document.addEventListener('click', (event) => {
      if (event.defaultPrevented) return;
      const elTarget = event.target as HTMLElement | null;
      const button = elTarget?.closest('button[command^="--copy"]') as HTMLButtonElement | null;
      if (!button) return;
      const targetId = button.getAttribute('commandfor');
      const target = targetId ? document.getElementById(targetId) : null;
      if (target) void copyFromTarget(button, target);
    });
  }
}
