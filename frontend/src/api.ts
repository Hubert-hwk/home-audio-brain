import { state } from './state';

export function getAuthToken(): string {
  const urlTok = new URLSearchParams(window.location.search).get('token');
  if (urlTok) {
    sessionStorage.setItem('hab_token', urlTok);
    return urlTok;
  }
  return sessionStorage.getItem('hab_token') || '';
}

export async function fetchJson<T = unknown>(url: string, options: RequestInit = {}): Promise<T> {
  const token = getAuthToken();
  const headers = new Headers(options.headers || {});
  if (token && !headers.has('X-Token')) headers.set('X-Token', token);
  if (!headers.has('X-Lang')) headers.set('X-Lang', state.lang);
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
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
