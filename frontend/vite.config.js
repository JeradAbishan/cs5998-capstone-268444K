import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { viteStaticCopy } from 'vite-plugin-static-copy'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const proxy = {
    '/api': {
      target: env.API_TARGET || 'http://127.0.0.1:8000',
      changeOrigin: true,
      rewrite: path => path.replace(/^\/api/, ''),
    },
  }
  return {
    plugins: [react(), tailwindcss(), viteStaticCopy({ targets: [
      { src: 'node_modules/tesseract.js/dist/worker.min.js', dest: 'ocr' },
      { src: 'node_modules/tesseract.js-core/*.wasm.js', dest: 'ocr' },
      { src: 'node_modules/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz', dest: 'ocr' },
      { src: 'node_modules/pdfjs-dist/wasm/*', dest: 'pdf-wasm' },
      { src: 'node_modules/pdfjs-dist/standard_fonts/*', dest: 'pdf-fonts' },
      { src: 'node_modules/pdfjs-dist/cmaps/*', dest: 'pdf-cmaps' },
    ] })],
    server: { host: '127.0.0.1', proxy },
    preview: { host: '127.0.0.1', proxy },
  }
})
