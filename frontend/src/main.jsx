import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Scale, Plus, MessageSquareText, LibraryBig, History, PanelLeft, X, ChevronRight, PanelsTopLeft, Workflow, MapPin } from 'lucide-react'
import '@fontsource/dm-serif-text/latin-400.css'
import './styles.css'
import { Chat } from './Chat'
import { Documents } from './Documents'
import { api } from './api'

const historyKey = 'lexadaptive.chat.v1'
function savedThreads() {
  try {
    const saved = JSON.parse(localStorage.getItem(historyKey))
    return Array.isArray(saved) ? saved.filter(t => typeof t.id === 'string' && Array.isArray(t.turns)) : []
  } catch { return [] }
}
const pageFromUrl = () => location.pathname.replace(/\/$/, '') === '/documents' ? 'documents' : 'chat'

function App() {
  const [page, setPage] = useState(pageFromUrl)
  const [menu, setMenu] = useState(false)
  const [threads, setThreads] = useState(savedThreads)
  const [active, setActive] = useState(() => threads[0]?.id || crypto.randomUUID())
  const [pending, setPending] = useState(null)
  const sending = useRef(false)
  const [draft, setDraft] = useState('')
  const [historyError, setHistoryError] = useState(false)
  const thread = threads.find(item => item.id === active)
  useEffect(() => {
    const back = () => { setPage(pageFromUrl()); setMenu(false) }
    window.addEventListener('popstate', back)
    return () => window.removeEventListener('popstate', back)
  }, [])
  useEffect(() => {
    try { localStorage.setItem(historyKey, JSON.stringify(threads)); setHistoryError(false) }
    catch { setHistoryError(true) }
  }, [threads])
  useEffect(() => {
    document.title = (page === 'chat' ? 'AI Legal Assistant' : 'Document Management') + ' · LexAdaptive AI'
  }, [page])
  function navigate(next) {
    const path = next === 'chat' ? '/' : '/documents'
    if (location.pathname !== path) history.pushState(null, '', path)
    setPage(next); setMenu(false)
  }
  function openThread(id) { setActive(id); setDraft(''); navigate('chat') }
  async function send(question, retryId) {
    question = question.trim()
    if (!question || sending.current) return
    const id = active, turnId = retryId || crypto.randomUUID()
    sending.current = true
    setPending({ id, turnId }); setDraft('')
    const turn = { id: turnId, question }
    setThreads(old => {
      const current = old.find(t => t.id === id)
      const turns = retryId ? current.turns.map(t => t.id === turnId ? turn : t) : [...current?.turns || [], turn]
      return [{ id, title: current?.title || question, turns }, ...old.filter(t => t.id !== id)]
    })
    let result
    try { result = { response: await api('/ask', { method: 'POST', body: JSON.stringify({ question }) }) } }
    catch (e) { result = { error: e.message } }
    setThreads(old => old.map(t => t.id !== id ? t : { ...t, turns: t.turns.map(v => v.id === turnId ? { ...v, ...result } : v) }))
    sending.current = false; setPending(null)
  }
  return <div className="shell">
    {menu && <button className="nav-shade" aria-label="Close navigation" onClick={() => setMenu(false)} />}
    <aside className={'sidebar ' + (menu ? 'open' : '')}>
      <div className="brand"><Scale size={34} strokeWidth={1.45} /><div><strong>LexAdaptive <em>AI</em></strong><small>Legal intelligence</small></div>
        <button className="menu-close iconbtn" aria-label="Close menu" onClick={() => setMenu(false)}><X /></button>
      </div>
      <button className="new-chat" onClick={() => openThread(crypto.randomUUID())}><Plus size={18} />New conversation</button>
      <nav aria-label="Workspace">
        {[[ 'chat', MessageSquareText, 'AI Legal Assistant' ], ['documents', LibraryBig, 'Document Management']].map(([id, Icon, label]) =>
          <a key={id} href={id === 'chat' ? '/' : '/documents'} aria-current={page === id ? 'page' : undefined} onClick={e => { if (!e.metaKey && !e.ctrlKey && !e.shiftKey) { e.preventDefault(); navigate(id) } }}><Icon size={18} />{label}</a>)}
      </nav>
      <div className="recents"><h2 className="overline">Recent conversations</h2>
        {threads.length ? threads.map(t => <button key={t.id} title={t.title} onClick={() => openThread(t.id)} className={active === t.id && page === 'chat' ? 'selected' : ''}><History size={14} /><span>{t.title}</span></button>)
          : <p>Your conversations will appear here.</p>}
      </div>
      <div className="sidebar-footer"><div className="jurisdiction-icon"><MapPin size={20} /></div><div><small>Jurisdiction</small><strong>Sri Lanka</strong></div></div>
    </aside>
    <main className="workspace">
      <header className="topbar"><div className="flex items-center gap-3"><button className="menu-open iconbtn" aria-label="Open navigation" onClick={() => setMenu(true)}><PanelLeft size={20} /></button><PanelsTopLeft className="crumb-icon" size={16} /><span className="crumb">Workspace</span><ChevronRight size={14} className="crumb" /><strong>{page === 'chat' ? 'AI Legal Assistant' : 'Document Management'}</strong></div><span className="mode"><Workflow size={14} />Adaptive retrieval</span></header>
      {page === 'chat' && <Chat key={active} turns={thread?.turns || []} draft={draft} setDraft={setDraft} send={send} busy={!!pending} pendingId={pending?.id === active ? pending.turnId : null} historyError={historyError} openDocs={() => navigate('documents')} />}
      <Documents visible={page === 'documents'} />
    </main>
  </div>
}

createRoot(document.getElementById('root')).render(<App />)
