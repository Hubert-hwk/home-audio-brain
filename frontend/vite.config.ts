import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_HTML = path.resolve(__dirname, '../core/web_ui.html');

function readLocale(code: 'zh' | 'en' | 'ja'): Record<string, string> {
  const file = path.resolve(__dirname, `src/i18n/${code}.json`);
  return JSON.parse(fs.readFileSync(file, 'utf-8')) as Record<string, string>;
}

/**
 * Injects the canonical trilingual dictionary into `<script id="hab-i18n-data" type="application/json">`
 * and mirrors the built single-file output directly into `core/web_ui.html`, keeping Python runtime
 * and Docker images 100% free of Node.js.
 */
function habSingleFilePlugin(): Plugin {
  return {
    name: 'hab-singlefile-i18n',
    transformIndexHtml(html) {
      const payload = JSON.stringify(
        {
          zh: readLocale('zh'),
          en: readLocale('en'),
          ja: readLocale('ja'),
        },
        null,
        2
      );
      const scriptTag = `<script id="hab-i18n-data" type="application/json">\n${payload}\n</script>`;
      return html.replace('<!--HAB_I18N_DATA-->', () => scriptTag);
    },
    writeBundle(_options, bundle) {
      const htmlAsset = bundle['index.html'];
      if (htmlAsset && htmlAsset.type === 'asset') {
        const content = (
          typeof htmlAsset.source === 'string'
            ? htmlAsset.source
            : Buffer.from(htmlAsset.source).toString('utf-8')
        ).replaceAll('\r\n', '\n');
        fs.writeFileSync(OUT_HTML, content, 'utf-8');
      }
    },
  };
}

export default defineConfig({
  plugins: [habSingleFilePlugin(), viteSingleFile()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    assetsInlineLimit: 100_000_000,
    // Keep readable identifiers and avoid mangling static `t('...')` keys audited by pytest.
    minify: false,
    cssMinify: false,
  },
});
