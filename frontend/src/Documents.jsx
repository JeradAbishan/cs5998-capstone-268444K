import React, { useCallback, useEffect, useRef, useState } from 'react'
import { BookOpen, CheckCheck, ChevronRight, ClipboardList, CloudUpload, FileText, FolderOpen, Layers3, LibraryBig, LoaderCircle, Plus, RefreshCw, Search, X } from 'lucide-react'
import { api } from './api'
import { prepare } from './extract'

function typeOf(sourceId) {
  if (sourceId.startsWith('pdf-')) return 'PDF'
  if (sourceId.startsWith('txt-')) return 'TXT'
  return 'Source'
}

export function Documents({ visible }) {
  const [library, setLibrary] = useState(null), [queue, setQueue] = useState([])
  const [error, setError] = useState(''), [loading, setLoading] = useState(false)
  const [drag, setDrag] = useState(false), [search, setSearch] = useState('')
  const [type, setType] = useState('All types'), [status, setStatus] = useState('All statuses')
  const [detail, setDetail] = useState(null)
  const picker = useRef(null), dialog = useRef(null), requestId = useRef(0), indexing = useRef(new Set())
  const refresh = useCallback(async () => {
    const seq = ++requestId.current
    setLoading(true)
    try { const data = await api('/documents'); if (seq === requestId.current) { setLibrary(data); setError('') } }
    catch (e) { if (seq === requestId.current) setError(e.message) }
    finally { if (seq === requestId.current) setLoading(false) }
  }, [])
  useEffect(() => { if (visible) refresh() }, [visible, refresh])
  function update(key, data) { setQueue(current => current.map(r => r.key === key ? { ...r, ...data } : r)) }
  async function read(files) {
    for (const file of files) {
      const key = crypto.randomUUID()
      setQueue(q => [...q, { key, title: file.name, type: file.name.split('.').pop().toUpperCase(), status: 'Reading', progress: 'Opening file…' }])
      try {
        const record = await prepare(file, progress => update(key, { progress }))
        setQueue(q => q.some(r => r.id === record.id && r.key !== key)
          ? q.filter(r => r.key !== key)
          : q.map(r => r.key === key ? { ...r, ...record, title: record.document.title, status: 'Review' } : r))
      } catch (e) { update(key, { status: 'Failed', error: e.message }) }
    }
  }
  async function index(row) {
    if (indexing.current.has(row.key)) return
    indexing.current.add(row.key)
    update(row.key, { status: 'Indexing', error: '' })
    dialog.current.close()
    try {
      const added = await api('/documents/' + encodeURIComponent(row.id), { method: 'PUT', body: JSON.stringify(row.document) })
      setLibrary(old => [{ source_id: row.id, title: row.title, passages: added.passages, sections: row.document.sections.length }, ...(old || []).filter(r => r.source_id !== row.id)])
      setQueue(old => old.filter(r => r.key !== row.key))
      await refresh()
    } catch (e) { update(row.key, { status: 'Review', error: e.message }) }
    finally { indexing.current.delete(row.key) }
  }
  const rows = [...queue, ...(library || []).map(r => ({ ...r, key: r.source_id, status: 'Indexed', type: typeOf(r.source_id) }))]
  const filtered = rows.filter(r => r.title.toLowerCase().includes(search.toLowerCase()) && (type === 'All types' || type === r.type) && (status === 'All statuses' || r.status === status))
  const selected = rows.find(r => r.key === detail)
  function inspect(r) { setDetail(r.key); dialog.current.showModal() }
  function dismiss(r) { dialog.current.close(); setQueue(q => q.filter(x => x.key !== r.key)) }
  const stats = [
    [LibraryBig, 'Total documents', library ? new Set(rows.map(r => r.id || r.key)).size : '—', 'blue'],
    [CheckCheck, 'Indexed', library?.length ?? '—', 'green'],
    [ClipboardList, 'Pending review', queue.filter(r => r.status === 'Review').length, 'gold'],
    [Layers3, 'Searchable passages', library ? library.reduce((n, r) => n + r.passages, 0).toLocaleString() : '—', 'purple'],
  ]
  return <section className="docs-page" hidden={!visible}>
    <div className="docs-inner">
      <div className="docs-title"><div><h1>Legal document collection</h1><p className="subtext">Manage the sources that power your legal assistant.</p></div><button className="primary" onClick={() => picker.current.click()}><Plus size={16} />Upload documents</button></div>
      <div className="stat-grid">{stats.map(([Icon, label, value, color]) => <div className="stat" key={label}><span className={'square ' + color}><Icon size={18} /></span><strong>{value}</strong><small>{label}</small></div>)}</div>
      <input hidden ref={picker} type="file" multiple accept=".pdf,.txt" onChange={e => { read(Array.from(e.target.files)); e.target.value = '' }} />
      <div className={'dropzone ' + (drag ? 'dragging' : '')} onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget)) setDrag(false) }} onDrop={e => { e.preventDefault(); setDrag(false); read(Array.from(e.dataTransfer.files)) }}>
        <div className="upload-mark"><CloudUpload size={28} strokeWidth={1.6} /></div><h2>Drop your legal documents here</h2><p>PDF, scanned PDF (English OCR), or plain text</p><button className="secondary" onClick={() => picker.current.click()}>Browse files</button>
      </div>
      <div className="library"><div className="lib-heading"><div className="flex items-center gap-2"><FolderOpen size={19} /><h2>Document library</h2></div><button className="iconbtn" disabled={loading} aria-label="Refresh document library" onClick={refresh}><RefreshCw size={16} className={loading ? 'animate-spin' : ''} /></button></div>
        <div className="filters"><label className="search"><Search size={16} /><input aria-label="Search documents" placeholder="Search documents…" value={search} onChange={e => setSearch(e.target.value)} /></label>
          <select aria-label="Filter by file type" value={type} onChange={e => setType(e.target.value)}>{['All types','PDF','TXT','Source'].map(x => <option key={x}>{x}</option>)}</select>
          <select aria-label="Filter by status" value={status} onChange={e => setStatus(e.target.value)}>{['All statuses','Indexed','Review','Indexing','Reading','Failed'].map(x => <option key={x}>{x}</option>)}</select></div>
        {error && <div role="status" className="notice">{error}</div>}
        <div className="table-scroll"><table><thead><tr>{['Document title','Type','Sections','Passages','Status',''].map(x => <th key={x}>{x}</th>)}</tr></thead>
          <tbody>{filtered.map(r => <tr key={r.key}><td><button className="file-link" onClick={() => inspect(r)}><FileText size={17} />{r.title}</button>{r.status === 'Reading' && <small>{r.progress}</small>}{r.error && <small className="row-error">{r.error}</small>}</td><td>{r.type}</td><td>{r.sections ?? r.document?.sections.length ?? '—'}</td><td>{r.passages ?? '—'}</td><td><span className={'status s-' + r.status}>{r.status}</span></td><td><button className="iconbtn" aria-label={'View ' + r.title} onClick={() => inspect(r)}><ChevronRight size={16} /></button></td></tr>)}</tbody></table></div>
        {!filtered.length && <div className="library-empty"><BookOpen size={24} /><strong>{loading ? 'Loading library…' : rows.length ? 'No matching documents' : error ? 'Library unavailable' : 'Your library is empty'}</strong><p>{rows.length ? 'Adjust the search or filters.' : error ? 'Refresh after the document index is connected.' : 'Upload a document to review and index its text.'}</p></div>}
      </div>
    </div>
    <dialog ref={dialog} className="modal"><div className="dialog-head"><span>Document details</span><button className="iconbtn" onClick={() => dialog.current.close()} aria-label="Close document details"><X size={18} /></button></div>
      {selected && <div className="dialog-content"><span className={'status s-' + selected.status}>{selected.status}</span><h2>{selected.title}</h2>
        <p className="subtext">{selected.type} · {selected.sections ?? selected.document?.sections.length ?? '—'} sections{selected.passages != null && ' · ' + selected.passages + ' searchable passages'}</p>
        {selected.error && <p className="notice">{selected.error}</p>}
        {selected.document && <div className="review-text">{selected.document.sections.map((s, i) => <section key={i}><h3>{s.heading}</h3><p>{s.text}</p></section>)}</div>}
        {selected.status === 'Indexed' && <p className="detail-note">This source is available for retrieval in the legal assistant.</p>}
        {['Reading','Indexing'].includes(selected.status) && <p className="detail-note flex gap-2"><LoaderCircle size={16} className="animate-spin" />{selected.status === 'Reading' ? selected.progress : 'Adding passages to the index…'}</p>}
        <div className="dialog-actions">{['Failed','Review'].includes(selected.status) && <button className="secondary" onClick={() => dismiss(selected)}>Discard upload</button>}{selected.status === 'Review' && <button className="primary" onClick={() => index(selected)}>Index document</button>}</div>
      </div>}
    </dialog>
  </section>
}
