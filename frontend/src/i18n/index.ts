import zh from './zh.json';
import en from './en.json';
import ja from './ja.json';

export type DictSchema = Record<keyof typeof zh, string>;
export type I18nKey = keyof typeof zh;

// Compile-time guard: `en` and `ja` must have the exact same key set as `zh`.
export const COMPILED_LOCALES: { zh: DictSchema; en: DictSchema; ja: DictSchema } = {
  zh,
  en: en satisfies DictSchema,
  ja: ja satisfies DictSchema,
};
