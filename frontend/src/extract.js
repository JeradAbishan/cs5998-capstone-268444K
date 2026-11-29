async function pdfSections(file, progress) {
  const pdfjs = await import('pdfjs-dist')
  const { default: workerUrl } = await import('pdfjs-dist/build/pdf.worker.min.mjs?url')
  pdfjs.GlobalWorkerOptions.workerSrc = workerUrl
  const pdf = await pdfjs.getDocument({
    data: await file.arrayBuffer(), wasmUrl: '/pdf-wasm/', standardFontDataUrl: '/pdf-fonts/',
    cMapUrl: '/pdf-cmaps/', cMapPacked: true, isEvalSupported: false,
  }).promise
  let ocr
  const sections = []
  try {
    if (pdf.numPages > 250) throw new Error('Split this file into PDFs of up to 250 pages.')
    for (let i = 1; i <= pdf.numPages; i++) {
      progress('Reading page ' + i + ' of ' + pdf.numPages)
      const page = await pdf.getPage(i)
      const content = await page.getTextContent()
      let text = content.items.map(item => item.str || '').join(' ').trim()
      if (!text) {
        progress('Recognizing text on page ' + i + ' of ' + pdf.numPages)
        const { createWorker } = await import('tesseract.js')
        ocr ??= await createWorker('eng', 1, {
          workerPath: '/ocr/worker.min.js', corePath: '/ocr', langPath: '/ocr',
        })
        const size = page.getViewport({ scale: 1 })
        const viewport = page.getViewport({ scale: Math.min(2, 2200 / Math.max(size.width, size.height)) })
        const canvas = document.createElement('canvas')
        canvas.width = Math.ceil(viewport.width)
        canvas.height = Math.ceil(viewport.height)
        await page.render({ canvas, viewport }).promise
        text = (await ocr.recognize(canvas)).data.text.trim()
        canvas.width = canvas.height = 0
      }
      if (text) sections.push({ heading: 'Page ' + i, text })
      page.cleanup()
    }
    return sections
  } finally {
    if (ocr) await ocr.terminate()
    await pdf.destroy()
  }
}

export async function prepare(file, progress) {
  const ext = file.name.split('.').pop().toLowerCase()
  if (!['pdf', 'txt'].includes(ext)) throw new Error('Choose a PDF or a plain text file.')
  const bytes = await file.arrayBuffer()
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  const id = ext + '-' + Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, '0')).join('')
  const sections = ext === 'pdf' ? await pdfSections(file, progress)
    : (new TextDecoder().decode(bytes).match(/[\s\S]{1,180000}/g) || [])
      .map((text, i) => ({ heading: 'Part ' + (i + 1), text: text.trim() })).filter(s => s.text)
  if (!sections.length) throw new Error('No readable text was found in this document.')
  if (sections.length > 250 || sections.some(s => s.text.length > 200000)) {
    throw new Error('This document exceeds the index limits. Split it into smaller files.')
  }
  return { id, document: { title: file.name.replace(/\.[^.]+$/, '').slice(0, 300) || 'Untitled document', sections } }
}
