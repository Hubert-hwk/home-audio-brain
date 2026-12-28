import { state } from './state';

const TOKEN_KEY = 'hab_token';
let unauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

export function setAuthToken(token: string): void {
  const clean = token.trim();
  if (clean) {
    localStorage.setItem(TOKEN_KEY, clean);
    sessionStorage.setItem(TOKEN_KEY, clean);
  } else {
    localStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(TOKEN_KEY);
  }
}

export function getAuthToken(): string {
  const params = new URLSearchParams(window.location.search);
  const urlTok = (params.get('token') || '').trim();
  if (urlTok) {
    setAuthToken(urlTok);
    // 存入浏览器本地后立即清除地址栏中的 ?token=，避免暴露或误分享
    params.delete('token');
    const nextSearch = params.toString();
    const cleanUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ''}${window.location.hash}`;
    try {
      window.history.replaceState(null, '', cleanUrl);
    } catch {
      // ignore history errors in restricted frames
    }
    return urlTok;
  }
  return localStorage.getItem(TOKEN_KEY) || sessionStorage.getItem(TOKEN_KEY) || '';
}

export async function fetchJson<T = unknown>(url: string, options: RequestInit = {}): Promise<T> {
  const token = getAuthToken();
  const headers = new Headers(options.headers || {});
  if (token && !headers.has('X-Token')) headers.set('X-Token', token);
  if (!headers.has('X-Lang')) headers.set('X-Lang', state.lang);
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
    if (res.status === 401 && unauthorizedHandler) {
      unauthorizedHandler();
    }
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { error?: string };
      if (errBody && errBody.error) detail = errBody.error;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function postJson<T = unknown>(url: string, body: unknown): Promise<T> {
  return fetchJson<T>(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
}
