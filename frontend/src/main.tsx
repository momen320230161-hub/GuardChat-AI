import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Activity, ArrowDownRight, ArrowRight, Check, ChevronRight, CircleHelp, GitFork, Layers3,
  MessageSquare, RotateCcw, Send, ShieldCheck, TriangleAlert } from 'lucide-react'
import './styles.css'

type Model = { id: string; name: string; available: boolean }
type Status = { run: string; recommended_model?: string | null; retention_minutes: number; models: Model[]; threat_available: boolean }
type Turn = { id: string; speaker: 'A' | 'B'; text: string; reply_to?: string }
type Review = 'Pending review' | 'False positive' | 'Dismissed' | 'Confirmed violation'
type Prediction = { model: string; label: string; score: number; threshold: number; flagged: boolean;
  latency_ms: number; profile: string; context_nodes: string[]; evaluated_edges: string[][];
  edge_attention: {source: string; weight: number}[] }
type Threat = { label: string; score: number; threshold: number; flagged: boolean; latency_ms: number; dataset: string }
type ContentLabel = 'normal' | 'offensive' | 'hatespeech'
type ContentScore = { category: ContentLabel; scores: Record<ContentLabel, number> }
const contentLabels: Record<ContentLabel, string> = {
  normal: 'Normal', offensive: 'Offensive language', hatespeech: 'Hate speech',
}
type Result = { target: string; redacted_text: string; predictions: Prediction[]; unavailable: string[];
  threat?: Threat | null;
  content?: ContentScore | null;
  graph: { nodes: {id: string; speaker: string; target: boolean}[]; edges: string[][] };
  context_impact: {relation: string; delta: number}[];
  explanation: {start: number; end: number; token: string; delta: number}[] }
type Entry = Turn & { result?: Result; review?: Review; error?: string }
type Metrics = { profile?: string; seed?: number; threat?: {dataset: string; n: number; positive_support: number;
  pr_auc_average_precision: number; precision: number; recall: number; false_positive_rate: number};
  full_text?: {run: string; n: number; positive_support: number; f1_macro: number; pr_auc_average_precision: number; recall: number};
  models: Record<string, {n: number; f1_macro: number;
  pr_auc_average_precision: number; recall: number; latency_ms_median: number}> }
type View = 'Conversation' | 'Graph' | 'Analytics'
const example = [
  { speaker: 'A', text: 'Someone posted a sweeping insult about a whole community in the group chat.' },
  { speaker: 'B', text: 'Please remove the insult. People from that community are welcome here.' },
] as const

async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...options, cache: 'no-store' })
  if (!response.ok) throw Error(response.status === 422 ? 'Check the message length and reply selection.' : 'The analysis service could not complete this request.')
  return response.json()
}

const pct = (value: number) => `${(value * 100).toFixed(1)}%`
const number = (value: number) => value.toFixed(1)
const nav = [{ name: 'Conversation', icon: MessageSquare }, { name: 'Graph', icon: GitFork }, { name: 'Analytics', icon: Activity }] as const
const identityFlag = (entry: Entry) => entry.result?.predictions.some(prediction => prediction.flagged) ?? false
const flagged = (entry: Entry) => Boolean(entry.result?.threat?.flagged || identityFlag(entry))
const flagLabels = (entry: Entry) => [
  ...(entry.result?.threat?.flagged ? ['Threatening language'] : []),
  ...(identityFlag(entry) ? ['Identity-directed abuse'] : []),
].join(' + ')

function App() {
  const [status, setStatus] = useState<Status>()
  const [metrics, setMetrics] = useState<Metrics>({models: {}})
  const [entries, setEntries] = useState<Entry[]>([])
  const [draft, setDraft] = useState('')
  const [speaker, setSpeaker] = useState<Turn['speaker']>('A')
  const [selected, setSelected] = useState('')
  const [reply, setReply] = useState('')
  const [chosen, setChosen] = useState<string[]>([])
  const [view, setView] = useState<View>('Conversation')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [details, setDetails] = useState(false)
  const [explanation, setExplanation] = useState<Result>()
  const [contextModel, setContextModel] = useState('')
  const generation = useRef(0)
  const pending = useRef<AbortController | null>(null)
  const touched = useRef(Date.now())
  const bottom = useRef<HTMLDivElement>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  const current = entries.find(entry => entry.id === selected)
  const predictions = current?.result?.predictions ?? []
  const threat = current?.result?.threat
  const content = current?.result?.content
  const available = status?.models.filter(model => model.available) ?? []
  const name = (id: string) => status?.models.find(model => model.id === id)?.name ?? id
  const inspected = predictions.find(model => model.model === contextModel) ?? predictions[0]
  const analyzed = entries.filter(entry => entry.result?.predictions.length || entry.result?.threat)
  const flaggedEntries = analyzed.filter(flagged)
  const reviewCount = flaggedEntries.filter(entry => !entry.review || entry.review === 'Pending review').length

  function reset() {
    generation.current += 1
    pending.current?.abort()
    setEntries([]); setDraft(''); setSelected(''); setReply(''); setExplanation(undefined)
    setDetails(false); setError(''); setBusy(false); setSpeaker('A'); setView('Conversation')
  }

  function refresh() {
    Promise.all([api<Status>('/api/status'), api<Metrics>('/api/metrics')]).then(([next, results]) => {
      setStatus(next); setMetrics(results); setError('')
      const ready = next.models.filter(model => model.available)
      setChosen(previous => {
        const retained = previous.filter(id => ready.some(model => model.id === id))
        if (retained.length) return retained
        const initial = ready.find(model => model.id === next.recommended_model) ?? ready[0]
        return initial ? [initial.id] : []
      })
    }).catch(() => setError('Analysis service offline. Start the local server and retry.'))
  }

  useEffect(refresh, [])
  useEffect(() => {
    const update = () => { touched.current = Date.now() }
    window.addEventListener('pointerdown', update)
    window.addEventListener('keydown', update)
    const clock = window.setInterval(() => {
      if (Date.now() - touched.current > (status?.retention_minutes ?? 60) * 60_000) reset()
    }, 2_000)
    return () => { clearInterval(clock); window.removeEventListener('pointerdown', update); window.removeEventListener('keydown', update) }
  }, [status?.retention_minutes])
  useEffect(() => { bottom.current?.scrollIntoView({block: 'nearest'}) }, [entries.length])

  function choose(entry: Entry) {
    setSelected(entry.id); setExplanation(undefined); setContextModel(''); setDetails(false)
  }

  async function request(turns: Turn[], models: string[], explain_model?: string) {
    const controller = new AbortController()
    pending.current = controller
    const prefix = turns.slice(-48)
    const ids = new Set(prefix.map(turn => turn.id))
    return api<Result>('/api/analyze', { method: 'POST', signal: controller.signal,
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ turns: prefix.map(({id, speaker, text, reply_to}) => ({
        id, speaker, text, reply_to: reply_to && ids.has(reply_to) ? reply_to : undefined,
      })), models, explain_model }) })
  }

  async function send(turns: readonly Pick<Turn, 'speaker' | 'text'>[], source: Entry[], parent?: string) {
    if (busy || !turns.length) return
    const token = generation.current
    setBusy(true); setDraft(''); setError(''); setReply(''); setExplanation(undefined); setContextModel('')
    let history = [...source]
    try {
      for (const item of turns) {
        if (token !== generation.current) return
        const entry: Entry = { ...item, id: crypto.randomUUID(), reply_to: parent }
        history = [...history, entry]
        setEntries(history); setSelected(entry.id)
        const models = status ? chosen : ['text']
        try {
          const result = await request(history, models)
          if (token !== generation.current) return
          history = [...history.slice(0, -1), {...entry, text: result.redacted_text, result}]
        } catch (failure) {
          if (token !== generation.current) return
          history = [...history.slice(0, -1), {...entry, error: (failure as Error).message}]
        }
        setEntries(history)
        parent = entry.id
      }
    } finally {
      if (token === generation.current) setBusy(false)
    }
  }

  async function explain(model: string) {
    if (!current || busy) return
    const token = generation.current
    setContextModel(model); setError(''); setBusy(true)
    try {
      const through = entries.slice(0, entries.findIndex(entry => entry.id === current.id) + 1)
      const result = await request(through, model === 'threat' ? [] : [model], model)
      if (token === generation.current) {
        if (result.unavailable.includes(model)) setError('The selected model is unavailable for explanation.')
        else setExplanation(result)
      }
    } catch (failure) {
      if (token === generation.current) setError((failure as Error).message)
    } finally {
      if (token === generation.current) setBusy(false)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (draft.trim()) void send([{speaker, text: draft.trim()}], entries, reply || undefined)
  }

  function review(value: Review) {
    setEntries(previous => previous.map(entry => entry.id === selected ? {...entry, review: value} : entry))
  }

  return <div className="app">
    <header className="topbar">
      <a className="brand" href="./" aria-label="GuardChat AI home"><span className="brandmark"><ShieldCheck size={21}/></span>GuardChat <span>AI</span></a>
      <div className="top-caption"><span className="divider"/> Moderation workspace</div>
      <button className="connection" onClick={refresh} title="Refresh model status"><i className={available.length ? 'ready' : ''}/>
        {available.length ? `${available.length} models ready` : status ? 'Models unavailable' : 'Check connection'}</button>
      <button className="icon-button reset-top" onClick={reset} aria-label="Reset session" title="Reset session"><RotateCcw size={17}/></button>
    </header>

    <div className="shell">
      <aside className="sidebar">
        <div className="side-main"><p className="aside-title">Workspace</p>
          <nav aria-label="Workspace views">{nav.map(({name, icon: Icon}) =>
            <button key={name} aria-current={view === name ? 'page' : undefined} onClick={() => setView(name)}>
              <Icon size={17}/>{name}{view === name && <ChevronRight className="nav-arrow" size={14}/>}
            </button>)}</nav>
          <div className="side-monitor"><p className="aside-title">Session</p>
            <span><i/> Private local chat</span>
            <div className="side-stat"><b>{analyzed.length}</b> analyzed <span>·</span> <b>{reviewCount}</b> to review</div>
          </div>
        </div>
        <div className="sidebar-footer"><ShieldCheck size={17}/><div>Session privacy<small>Clears after {status?.retention_minutes ?? 60} min idle</small></div></div>
      </aside>

      <main className="main">
        <div className="pagehead">
          <div><div className="breadcrumb">Workspace <ChevronRight size={13}/> {view}</div>
            <h1>{view === 'Conversation' ? 'Conversation lab' : view === 'Graph' ? 'Conversation graph' : 'Safety analytics'}</h1>
            <p>{view === 'Conversation' ? 'Test moderation in a two-person chat.' : view === 'Graph' ? 'Inspect the earlier turns available to a selected message.' : 'Inspect moderation outcomes and held-out research metrics.'}</p>
          </div>
          <span className="profile"><Layers3 size={15}/>{status?.run ?? 'Local session'}</span>
        </div>

        {error && <div className="notice" role="status"><TriangleAlert size={16}/>{error}<button onClick={refresh}>Retry</button></div>}

        {view === 'Conversation' && <div className="workspace">
          <section className="chat panel" aria-labelledby="chat-title">
            <div className="panel-head"><span className="chat-icon"><MessageSquare size={18}/></span>
              <div><h2 id="chat-title">Chat session</h2><p>Two participants</p></div>
              <button className="quiet" onClick={reset} disabled={!entries.length && !draft}>Clear chat</button>
            </div>
            <div className="messages" aria-label="Chat messages">
              {!entries.length && <div className="empty-chat"><span className="empty-icon"><MessageSquare size={24}/></span>
                <h3>Start a conversation</h3><p>Send a message as either participant, then select it to inspect the model’s assessment.</p>
                <button className="secondary" onClick={() => void send(example, [])} disabled={busy}>Try a contextual example <ArrowRight size={15}/></button>
              </div>}
              {entries.map(entry => <article className={`turn side-${entry.speaker}${entry.id === selected ? ' selected' : ''}`} key={entry.id}>
                <span className="avatar">{entry.speaker}</span>
                <div><button className="bubble" onClick={() => choose(entry)} aria-pressed={entry.id === selected}>
                  <span>Participant {entry.speaker}{entry.reply_to && <small> · Reply</small>}</span>
                  <p>{entry.text}</p>
                  {flagged(entry) && <em><TriangleAlert size={12}/> {flagLabels(entry)} · {entry.review ?? 'Pending review'}</em>}
                  {entry.error && <em>{entry.error}</em>}
                </button>
                <button className="reply" disabled={busy} onClick={() => {setReply(entry.id); composer.current?.focus()}}>Reply</button></div>
              </article>)}
              <div ref={bottom}/>
            </div>
            <form className="composer" onSubmit={submit}>
              {reply && <div className="reply-line"><ArrowDownRight size={14}/> Replying to message {entries.findIndex(entry => entry.id === reply) + 1}
                <button type="button" onClick={() => setReply('')}>Cancel</button></div>}
              <div className="write"><textarea ref={composer} aria-label="Message" rows={2} maxLength={2000}
                placeholder={`Write as participant ${speaker}…`} value={draft} onChange={event => setDraft(event.target.value)}
                onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault(); event.currentTarget.form?.requestSubmit()
                } }}/>
                <button className="primary send" disabled={busy || !draft.trim()}><Send size={15}/> Send</button></div>
              <div className="composer-foot"><span>Sending as</span><div className="segments" aria-label="Choose participant">
                {(['A', 'B'] as const).map(who => <button key={who} type="button" aria-pressed={speaker === who}
                  onClick={() => setSpeaker(who)}>Participant {who}</button>)}</div>
                <small role="status">{busy ? 'Analyzing…' : `${draft.length}/2,000`}</small></div>
            </form>
          </section>

          <aside className="inspector panel" aria-labelledby="inspect-title">
            <div className="panel-head"><span className="inspect-icon"><ShieldCheck size={19}/></span>
              <div><h2 id="inspect-title">Message assessment</h2><p>Threatening language and identity-directed abuse</p></div>
              <button className="icon-button help" onClick={() => setDetails(!details)} aria-expanded={details} aria-label="About scores"><CircleHelp size={18}/></button>
            </div>
            <div className="inspect-body">
              {details && <p className="callout">Threatening-language and identity-directed abuse scores come from separately trained models. Scores assess the selected message. Review the conversation before making a policy decision.</p>}
              {current && <section className={`threat-panel${threat?.flagged ? ' threat-flagged' : ''}`} aria-label="Threatening language assessment">
                <h3><TriangleAlert size={15}/> Threatening language</h3>
                {threat ? <>
                  <div className="threat-result"><strong>{threat.flagged ? 'Review recommended' : 'Below review threshold'}</strong><b>{(threat.score * 100).toFixed(2)}%</b></div>
                  <div className="meter" role="meter" aria-valuenow={threat.score * 100} aria-valuemin={0} aria-valuemax={100}
                    aria-label="Threatening language score"><span style={{width: pct(threat.score)}}/><i style={{left: pct(threat.threshold)}}/></div>
                  <div className="threat-foot"><small>{threat.dataset} · Threshold {pct(threat.threshold)}</small>
                    <button className="quiet" disabled={busy} onClick={() => void explain('threat')}>Explain threat score</button></div>
                </> : <p className="muted" role="status">{busy ? 'Checking for threatening language…' : current.error ?? 'Threat assessment unavailable for this message.'}</p>}
              </section>}
              {content && <details className="content-profile">
                <summary>HateXplain language assessment <strong>Top score {pct(content.scores[content.category])} for {contentLabels[content.category]}</strong></summary>
                <dl>{Object.entries(contentLabels).map(([key, label]) => <div key={key}>
                  <dt>{label}</dt><dd>{pct(content.scores[key as ContentLabel])}</dd>
                </div>)}</dl>
                <p className="muted">Separate, single-message classifier trained on HateXplain labels.</p>
              </details>}
              <div className="model-picker"><h3>Identity-directed abuse models</h3>
                {!status && <p className="muted">Connect to the local analysis server.</p>}
                {status?.models.map(model => <label key={model.id}><input type="checkbox" disabled={!model.available || busy}
                  checked={chosen.includes(model.id)} onChange={() => setChosen(previous => previous.length === 1 && previous[0] === model.id
                    ? previous : previous.includes(model.id)
                    ? previous.filter(id => id !== model.id) : [...previous, model.id])}/>
                  {model.name}{!model.available && <small>Unavailable</small>}</label>)}
                <p className="muted">Selection applies to the next message. Auxiliary assessments run independently.</p>
              </div>
              {!current ? <div className="inspect-empty"><Check size={16}/><span>Message scores will appear here.</span></div> :
                <div className="assessment"><h3>Selected message <span>{entries.findIndex(entry => entry.id === selected) + 1}</span></h3>
                {!predictions.length && <p className="muted">{busy ? 'Waiting for abuse analysis…' : 'No identity-directed abuse scores available.'}</p>}
                {predictions.map(model => <div className="score" key={model.model}>
                  <div><button className="score-name" aria-pressed={inspected?.model === model.model} disabled={busy}
                    onClick={() => {setContextModel(model.model); setExplanation(undefined)}}>{name(model.model)}</button>
                    <strong>{pct(model.score)}</strong></div>
                  <div className="meter" role="meter" aria-valuenow={model.score * 100} aria-valuemin={0} aria-valuemax={100}
                    aria-label={name(model.model)}><span style={{width: pct(model.score)}}/><i style={{left: pct(model.threshold)}}/></div>
                  <small>{model.flagged ? 'Review recommended' : 'Below review threshold'} · {model.profile} · {number(model.latency_ms)} ms</small>
                </div>)}
                {inspected && <div className="assessment-actions"><button className="secondary" disabled={busy} onClick={() => void explain(inspected.model)}>Explain score</button>
                  <button className="quiet" onClick={() => setView('Graph')}>View context <ChevronRight size={14}/></button></div>}
                {explanation?.target === current.id && <div className="explain"><h3>Score impact</h3>
                  <div className="span-list">{[...explanation.explanation].sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 8)
                    .map(item => <mark key={item.start} title={`Score change when masked: ${number(-item.delta * 100)} points`}>
                      {item.token} <small>{item.delta >= 0 ? '+' : ''}{number(item.delta * 100)}</small></mark>)}</div>
                  <p className="muted">Difference in score, in percentage points, when each span is masked.</p>
                  {!!explanation.context_impact.length && <div><h3>Graph relation impact</h3>
                    <ul>{explanation.context_impact.map(item => <li key={item.relation}>
                      {({previous: 'Chronological links', reply: 'Reply links', speaker: 'Same-speaker links'} as Record<string,string>)[item.relation]}: {number(item.delta * 100)} points
                    </li>)}</ul><p className="muted">Change in score when each relation is removed separately.</p></div>}
                  {!!explanation?.predictions.find(item => item.model === contextModel)?.edge_attention.length &&
                    <div><h3>GAT incoming-edge attention</h3>
                      <ul>{explanation?.predictions.find(item => item.model === contextModel)?.edge_attention.map(item =>
                        <li key={item.source}>{item.source}: {number(item.weight * 100)}%</li>)}</ul>
                      <p className="muted">Final-layer attention diagnostic, not a causal explanation.</p>
                    </div>}
                </div>}
                {flagged(current) && <div className="review"><h3>Human review</h3>
                  <label>Review decision<select value={current.review ?? 'Pending review'} onChange={event => review(event.target.value as Review)}>
                    {['Pending review', 'False positive', 'Dismissed', 'Confirmed violation'].map(item => <option key={item}>{item}</option>)}</select></label></div>}
              </div>}
            </div>
          </aside>
        </div>}

        {view === 'Graph' && <section className="panel graph-panel">
          <div className="panel-head"><span className="inspect-icon"><GitFork size={19}/></span>
            <div><h2>Message context</h2><p>Arrows point from earlier to later turns</p></div>
            <select aria-label="Select a message" value={selected} onChange={event => {
              const entry = entries.find(item => item.id === event.target.value); if (entry) choose(entry)
            }}><option value="" disabled>Select a message</option>{entries.map((entry, index) =>
              <option key={entry.id} value={entry.id}>Message {index + 1} · Participant {entry.speaker}</option>)}</select>
          </div>
          {metrics.full_text && <div className="panel research"><div className="panel-head"><span className="inspect-icon"><Activity size={18}/></span><div>
            <h2>Full-data identity-directed abuse model</h2><p>Text-only DistilBERT · {metrics.full_text.n.toLocaleString()} CAD test messages</p>
          </div></div><div className="distribution">
            <span>Macro F1 <b>{pct(metrics.full_text.f1_macro)}</b></span>
            <span>Average precision <b>{pct(metrics.full_text.pr_auc_average_precision)}</b></span>
            <span>Recall <b>{pct(metrics.full_text.recall)}</b></span>
          </div></div>}
          {current?.result ? <div className="graph-content">
            {!!predictions.length && <label className="graph-select">Model context <select value={inspected?.model}
              onChange={event => setContextModel(event.target.value)}>{predictions.map(item => <option key={item.model} value={item.model}>{name(item.model)}</option>)}</select></label>}
            <Graph result={current.result} inspected={inspected} entries={entries} onSelect={choose}/>
            <div className="legend"><span><i/> Earlier turn</span><span><i className="used"/> Used by selected model</span><span><i className="target"/> Target</span>
              <span>Solid: preceding · dashed: reply · dotted: same participant</span></div>
          </div> : <div className="page-empty"><GitFork size={25}/><h3>No message context yet</h3><p>Send a message, then select it here.</p>
            <button className="secondary" onClick={() => setView('Conversation')}>Open conversation</button></div>}
        </section>}

        {view === 'Analytics' && <section className="analytics">
          <div className="stats">{[['Analyzed messages', analyzed.length], ['Flagged messages', flaggedEntries.length], ['Pending review', reviewCount],
            ['Median live latency', (() => {
              const list = analyzed.flatMap(entry => [
                ...(entry.result?.predictions.map(item => item.latency_ms) ?? []),
                ...(entry.result?.threat ? [entry.result.threat.latency_ms] : []),
              ]).sort((a, b) => a - b)
              return list.length ? `${number((list[Math.floor((list.length - 1) / 2)] + list[Math.floor(list.length / 2)]) / 2)} ms` : '—'
            })()]].map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div>
          <div className="panel research"><div className="panel-head"><span className="inspect-icon"><Activity size={19}/></span><div>
            <h2>Held-out identity-directed abuse evaluation</h2><p>{metrics.profile ? `${metrics.profile} profile · seed ${metrics.seed} · CAD` : 'No evaluation file loaded'}</p></div></div>
            {Object.keys(metrics.models).length ? <div className="table-wrap"><table><thead><tr><th>Model</th><th>Test N</th><th>Macro F1</th><th>Average precision</th><th>Recall</th><th>Median latency</th></tr></thead><tbody>
              {Object.entries(metrics.models).map(([key, value]) => <tr key={key}><th scope="row">{name(key)}</th><td>{value.n}</td>
                <td>{pct(value.f1_macro)}</td><td>{pct(value.pr_auc_average_precision)}</td><td>{pct(value.recall)}</td><td>{number(value.latency_ms_median)} ms</td></tr>)}
            </tbody></table></div> : <p className="table-empty">Run the research notebook to produce evaluation results.</p>}
          </div>
          {metrics.threat && <div className="panel research"><div className="panel-head"><span className="inspect-icon"><TriangleAlert size={18}/></span><div>
            <h2>Held-out threat evaluation</h2><p>{metrics.threat.dataset} · {metrics.threat.n.toLocaleString()} comments · {metrics.threat.positive_support.toLocaleString()} positives</p>
          </div></div><div className="distribution">
            <span>Precision <b>{pct(metrics.threat.precision)}</b></span><span>Recall <b>{pct(metrics.threat.recall)}</b></span>
            <span>Average precision <b>{pct(metrics.threat.pr_auc_average_precision)}</b></span>
            <span>False-positive rate <b>{pct(metrics.threat.false_positive_rate)}</b></span>
          </div></div>}
          <div className="panel research"><div className="panel-head"><span className="inspect-icon"><TriangleAlert size={18}/></span>
            <div><h2>Recent safety events</h2><p>Local session only</p></div></div>
            {flaggedEntries.length ? <ul className="events">{flaggedEntries.slice(-8).reverse().map(entry =>
              <li key={entry.id}><button onClick={() => {choose(entry); setView('Conversation')}}>Message {entries.indexOf(entry) + 1}</button>
                <span>{flagLabels(entry)}</span><span>{entry.review ?? 'Pending review'}</span></li>)}</ul>
              : <p className="table-empty">No flagged messages in this session.</p>}
            <div className="distribution"><span>Identity-directed abuse flagged <b>{analyzed.filter(identityFlag).length}</b></span>
              <span>Threatening language flagged <b>{analyzed.filter(entry => entry.result?.threat?.flagged).length}</b></span>
              <span>Below all selected thresholds <b>{analyzed.length - flaggedEntries.length}</b></span></div>
          </div>
        </section>}
        <footer className="main-footer"><span><ShieldCheck size={14}/> Local research workspace</span><span>Content assessment with human review</span></footer>
      </main>
    </div>
  </div>
}

function Graph({result, inspected, entries, onSelect}: {
  result: Result; inspected?: Prediction; entries: Entry[]; onSelect: (entry: Entry) => void
}) {
  const {nodes, edges} = result.graph
  const width = Math.max(580, nodes.length * 96 + 40)
  const x = (index: number) => nodes.length === 1 ? width / 2 : 64 + index * (width - 128) / (nodes.length - 1)
  const y = (speaker: string) => speaker === 'A' ? 95 : 200
  return <div className="svg-wrap"><svg viewBox={`0 0 ${width} 276`} role="group" aria-label="Interactive conversation graph">
    <defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#75625a"/></marker></defs>
    {edges.map(([source, destination, relation], index) => {
      const a = nodes.findIndex(node => node.id === source), b = nodes.findIndex(node => node.id === destination)
      if (a < 0 || b < 0) return null
      const used = inspected?.evaluated_edges.some(edge => edge[0] === source && edge[1] === destination && edge[2] === relation)
      const x1 = x(a) + 23, x2 = x(b) - 25, y1 = y(nodes[a].speaker), y2 = y(nodes[b].speaker)
      const lift = relation === 'reply' ? -58 : relation === 'speaker' ? 47 : 0
      return <path key={index} d={`M${x1} ${y1} Q${(x1+x2)/2} ${(y1+y2)/2 + lift} ${x2} ${y2}`} fill="none"
        stroke={used ? '#9e492c' : '#a9a9a0'} strokeWidth={used ? 2.5 : 1.75} markerEnd="url(#arrow)"
        strokeDasharray={relation === 'reply' ? '6 4' : relation === 'speaker' ? '2 5' : undefined}><title>{relation}</title></path>
    })}
    {nodes.map((node, index) => {
      const entry = entries.find(item => item.id === node.id)
      const used = inspected?.context_nodes.includes(node.id)
      const choose = () => { if (entry) onSelect(entry) }
      return <g key={node.id} transform={`translate(${x(index)},${y(node.speaker)})`} tabIndex={0} role="button"
        aria-label={`Message ${entry ? entries.indexOf(entry) + 1 : index + 1}, participant ${node.speaker}`}
        onClick={choose} onKeyDown={event => {if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); choose()}}}>
        <circle r="23" fill={node.target ? '#243a36' : used ? '#f3dcca' : '#ecece5'}/>
        <text y="5" textAnchor="middle" fill={node.target ? '#fff' : '#23342e'}>{node.speaker}</text>
        <text y="44" textAnchor="middle" fill="#4e5850" fontSize="12">{node.target ? 'Target' : `Message ${entry ? entries.indexOf(entry) + 1 : index + 1}`}</text>
      </g>
    })}
  </svg></div>
}

import { createRoot } from 'react-dom/client'
createRoot(document.getElementById('root')!).render(<App/>)
