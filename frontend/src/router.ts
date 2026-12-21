import type { HealthResponse } from './types';

export interface RouteHandlers {
  selectDay: (dateStr: string) => Promise<void>;
  runFilteredView: () => Promise<void>;
  loadCommitmentsView: () => Promise<void>;
  loadDiscoverView: () => Promise<void>;
  loadDigestView: (mode?: string) => Promise<void>;
  loadPersonView: (name: string) => Promise<void>;
  loadHotwordsView: () => Promise<void>;
  loadStats: () => Promise<void>;
  loadHealth: () => Promise<HealthResponse | null>;
  loadCalendar: (ym: string) => Promise<void>;
  renderCalendar: (year: number, month: number) => void;
  renderSidebarNav: () => void;
  refreshActiveView: () => Promise<void>;
}

let activeHandlers: RouteHandlers | null = null;

export function registerRouteHandlers(handlers: RouteHandlers): void {
  activeHandlers = handlers;
}

export function getHandlers(): RouteHandlers {
  if (!activeHandlers) {
    throw new Error('Route handlers have not been initialized');
  }
  return activeHandlers;
}
