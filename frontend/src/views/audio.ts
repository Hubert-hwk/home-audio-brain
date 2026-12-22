import { getAuthToken } from '../api';
import { state, t } from '../state';
import { errMessage, showToast } from '../utils/dom';

let currentAudioMemoryId: number | null = null;
let activePlayingRow: HTMLElement | null = null;

export function playAudioSnippet(
  memoryId: number,
  startSec: number,
  labelText: string,
  rowEl: HTMLElement | null = null
): void {
  const dock = document.getElementById('audioDock');
  const player = document.getElementById('globalAudio') as HTMLAudioElement | null;
  const title = document.getElementById('audioDockTitle');
  if (!dock || !player) return;

  if (activePlayingRow) activePlayingRow.classList.remove('playing');
  activePlayingRow = rowEl;
  if (activePlayingRow) activePlayingRow.classList.add('playing');

  const seekTo = Math.max(0, Number(startSec || 0) - 0.3);
  if (title) title.textContent = labelText || t('audio.fallback_title', { id: memoryId });
  dock.classList.add('show');
  document.body.classList.add('audio-dock-open');

  const token = getAuthToken();
  const qs = new URLSearchParams();
  qs.set('lang', state.lang);
  if (token) qs.set('token', token);
  const targetUrl = `/api/audio/${memoryId}?${qs.toString()}`;

  const startPlayback = (): void => {
    try {
      player.currentTime = seekTo;
    } catch {
      // ignore seek errors before metadata is ready
    }
    player.play().catch((err: unknown) => {
      showToast(t('audio.play_failed', { error: errMessage(err) }));
    });
  };

  if (currentAudioMemoryId !== memoryId) {
    currentAudioMemoryId = memoryId;
    player.src = targetUrl;
    player.addEventListener('loadedmetadata', startPlayback, { once: true });
    player.load();
  } else {
    startPlayback();
  }
}

export function bindAudioDock(): void {
  document.getElementById('audioDockClose')?.addEventListener('click', () => {
    const dock = document.getElementById('audioDock');
    const player = document.getElementById('globalAudio') as HTMLAudioElement | null;
    if (player) player.pause();
    if (dock) dock.classList.remove('show');
    document.body.classList.remove('audio-dock-open');
    if (activePlayingRow) {
      activePlayingRow.classList.remove('playing');
      activePlayingRow = null;
    }
  });
  document.getElementById('globalAudio')?.addEventListener('error', () => {
    showToast(t('audio.load_failed'));
  });
}
