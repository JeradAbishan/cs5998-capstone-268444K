import React, { useEffect, useRef, useState } from 'react'
import { ArrowUp, BookOpen, Check, ChevronRight, Clock3, Copy, FileText, FolderOpen, House, Landmark, Layers3, LoaderCircle, MessagesSquare, Network, PanelRight, RefreshCw, Scale, ShieldCheck, UsersRound, X } from 'lucide-react'

const prompts = [
  [House, 'Property law', 'What documents are needed to transfer land ownership in Sri Lanka?', 'blue'],
  [UsersRound, 'Family law', 'How is a marriage registered under Sri Lankan law?', 'purple'],
  [Landmark, 'Inheritance', 'How is property distributed when someone dies without a will?', 'gold'],
]
const strategies = [['BM25', '#4d74cc'], ['Dense', '#29998e'], ['Hybrid', '#8a69cd'], ['Hierarchical', '#c99546']]

function Welcome({ choose }) {
  return <div className="welcome">
    <div className="hero"><div className="hero-art" aria-hidden="true" /><div className="hero-copy">
      <span className="hero-kicker"><span />Sri Lankan law</span>
      <h1>AI Legal Assistant</h1><p>Explore family and property law with answers grounded in your legal documents.</p>
    </div></div>
    <div className="section-title"><MessagesSquare size={17} /><h2>Start with a question</h2></div>
    <div className="prompt-list">{prompts.map(([Icon, title, question, color]) =>
      <button key={title} className="prompt" onClick={() => choose(question)}>
        <span className={'square ' + color}><Icon size={20} /></span><span><strong>{title}</strong><small>{question}</small></span><ChevronRight size={16} className="ml-auto shrink-0 text-slate-400" />
      </button>)}</div>
  </div>
}

function Inspector({ result, pending, openDocs, viewSource, close }) {
  return <div className="inspector-inner">
    <div className="inspect-heading"><span className="square blue"><Network size={20} /></span><h2>Retrieval intelligence</h2>{close && <button className="iconbtn ml-auto" aria-label="Close insights" onClick={close}><X size={18} /></button>}</div>
    <p className="subtext">How your question is matched to evidence.</p>
    <div className="strategy"><span className="overline">Selected strategy</span><strong><Layers3 size={18} />{result?.route || (pending ? 'Retrieving…' : 'Awaiting question')}</strong></div>
    <h3>{result?.score_kind === 'probability' ? 'Router probabilities' : 'Expected relevance (nDCG@10)'}</h3>
    <div className="bars">{strategies.map(([name, color]) => { const p = result?.strategy_scores?.[name]; return <div key={name}><div className="bar-label"><span><i style={{ background: color }} />{name}</span><b>{p == null ? '—' : result.score_kind === 'probability' ? Math.round(100 * p) + '%' : p.toFixed(2)}</b></div><div className="track"><div style={{ width: (100 * (p || 0)) + '%', background: color }} /></div></div> })}</div>
    {result?.score_kind === 'expected_ndcg' && <p className="subtext">Router v2 weighs expected relevance against each strategy's typical speed.</p>}
    <div className="rule" /><h3>Retrieval performance</h3>
    <div className="performance"><div><Clock3 /><small>Retrieval time</small><b>{result ? result.retrieval_ms + ' ms' : '—'}</b></div><div><Layers3 /><small>Passages</small><b>{result?.retrieved_count ?? '—'}</b></div></div>
    {result && <p className={'evidence ' + (result.abstained ? 'warn' : '')}><ShieldCheck size={14} />{result.abstained ? 'Insufficient evidence' : result.fallback ? 'Cited extracts (generator unavailable)' : 'Evidence available'}</p>}
    <div className="rule" /><h3>Retrieved sources</h3>
    {result?.sources?.length ? result.sources.map(s => <button className="source-btn" key={s.id} onClick={() => viewSource(s)}><FileText size={16} /><span>{s.title}<small>{s.section} · [{s.id}]</small></span></button>) :
      <div className="source-empty"><BookOpen size={22} /><p>Cited passages will appear here.</p></div>}
    <button className="text-button" onClick={openDocs}><FolderOpen size={15} />Open document library</button>
  </div>
}

function Turn({ turn, loading, busy, retry, viewSource, select }) {
  const [copied, setCopied] = useState(false)
  const [copyError, setCopyError] = useState(false)
  const answer = turn.response
  async function copy() {
    try { await navigator.clipboard.writeText(answer.answer); setCopied(true); setTimeout(() => setCopied(false), 1600) }
    catch { setCopyError(true) }
  }
  return <article className="turn"><div className="user-bubble">{turn.question}</div>
    <div className="assistant-label"><span><Scale size={16} /></span>LexAdaptive AI</div>
    <div className="answer-card">{loading ? <div className="flex items-center gap-2"><LoaderCircle size={16} className="animate-spin" />Searching legal sources…</div>
      : answer ? <><div className="answer-text">{answer.answer.split(/(\[\d+\])/g).map((part, i) => {
        const s = /^\[\d+\]$/.test(part) && answer.sources.find(s => s.id === Number(part.slice(1, -1)))
        return s ? <button className="citation" key={i} onClick={() => viewSource(s)}>{part}</button> : part
      })}</div><div className="turn-actions"><button onClick={copy}>{copied ? <Check /> : <Copy />}{copied ? 'Copied' : 'Copy'}</button><button onClick={retry} disabled={busy}><RefreshCw />Regenerate</button><button onClick={select}><Network />Insights</button></div>{copyError && <small>Clipboard unavailable. Select the answer to copy it.</small>}</>
        : <><p role="alert">{turn.error || 'This request was interrupted.'}</p><button disabled={busy} className="text-button" onClick={retry}><RefreshCw size={14} />Try again</button></>}
    </div></article>
}

export function Chat({ turns, draft, setDraft, send, busy, pendingId, historyError, openDocs }) {
  const [selected, setSelected] = useState(null)
  const [source, setSource] = useState(null)
  const sourceDialog = useRef(null), insights = useRef(null), input = useRef(null), scroll = useRef(null)
  const result = turns.find(t => t.id === selected)?.response || turns.at(-1)?.response
  useEffect(() => { if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight }, [turns, pendingId])
  function viewSource(s) { setSource(s); sourceDialog.current.showModal() }
  function submit() { if (!busy && draft.trim()) { setSelected(null); send(draft) } }
  const panel = { result, pending: !!pendingId, openDocs: () => { insights.current?.close(); openDocs() }, viewSource }
  return <div className="chat-layout">
    <section className="chat-column" aria-label="Legal assistant">
      <div className="chat-head"><div><span className="tiny-dot" />{turns.length ? 'Conversation' : 'New conversation'}</div><button className="mobile-insights" onClick={() => insights.current.showModal()}><PanelRight size={15} />Insights</button><span className="chat-scope"><Scale size={15} />Family &amp; property law</span></div>
      <div className="chat-scroll" ref={scroll}>{turns.length ? <div className="turn-list">{turns.map(t => <Turn key={t.id} turn={t} busy={busy} loading={pendingId === t.id} retry={() => { setSelected(null); send(t.question, t.id) }} viewSource={viewSource} select={() => { setSelected(t.id); if (window.matchMedia('(max-width: 980px)').matches) insights.current.showModal() }} />)}</div> :
        <Welcome choose={q => { setDraft(q); input.current.focus() }} />}</div>
      <div className="composer-wrap">{historyError && <p role="status" className="notice">Browser storage is full. New messages are available in this session.</p>}
        <form className="composer" onSubmit={e => { e.preventDefault(); submit() }}><textarea ref={input} aria-label="Legal question" maxLength={4000} placeholder="Ask a question about Sri Lankan law…" value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit() } }} />
          <div className="composer-bottom"><span><BookOpen size={14} />Legal research</span><button aria-label="Send question" disabled={busy || !draft.trim()}>{busy ? <LoaderCircle className="animate-spin" size={18} /> : <ArrowUp size={20} />}</button></div>
        </form><p className="legal-note"><ShieldCheck size={13} />For legal research. Consult a qualified lawyer for legal advice.</p></div>
    </section>
    <aside className="inspector"><Inspector {...panel} /></aside>
    <dialog className="modal" ref={insights}><Inspector {...panel} close={() => insights.current.close()} /></dialog>
    <dialog className="modal" ref={sourceDialog}><div className="dialog-head"><div className="flex items-center gap-2"><FileText size={18} />Source passage</div><button className="iconbtn" onClick={() => sourceDialog.current.close()} aria-label="Close source"><X size={19} /></button></div>{source && <div className="dialog-content"><h2>{source.title}</h2><p className="subtext">{source.section} · Passage {source.ordinal} · [{source.id}]</p><blockquote>{source.body}</blockquote></div>}</dialog>
  </div>
}
