import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, ArrowUpRight, BadgeCheck, Camera, ChartNoAxesColumn, ChevronRight, CircleHelp, Clock3, Cpu, FileImage, FlaskConical, Gauge, ImagePlus, Leaf, LoaderCircle, ShieldCheck, Sparkles, UploadCloud, X } from 'lucide-react'
import './style.css'

const API = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')
const classes = ['No Ghee', 'Light Ghee', 'Moderate Ghee', 'Heavy Ghee']

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [status, setStatus] = useState({ loading: true, ready: false, message: 'Checking model service…' })
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const inputRef = useRef(null)

  useEffect(() => {
    fetch(`${API}/api/v1/model/status`).then(r => r.json()).then(s => setStatus({ loading: false, ...s })).catch(() => setStatus({ loading: false, ready: false, message: 'API unavailable. Start the backend to connect.' }))
  }, [])
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  function choose(f) {
    if (!f) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(f.type)) { setError('Please select a JPG, PNG or WEBP image.'); return }
    if (f.size > 10 * 1024 * 1024) { setError('Image must be 10 MB or smaller.'); return }
    setFile(f); setPreview(URL.createObjectURL(f)); setResult(null); setError('')
  }
  async function analyze() {
    if (!file) return
    setBusy(true); setError(''); setResult(null)
    const body = new FormData(); body.append('file', file)
    try {
      const response = await fetch(`${API}/api/v1/predict`, { method: 'POST', body })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Prediction failed')
      setResult(data)
    } catch (e) { setError(e.message || 'Could not connect to the prediction service.') }
    finally { setBusy(false) }
  }
  function reset() { setFile(null); setPreview(''); setResult(null); setError(''); if (inputRef.current) inputRef.current.value = '' }

  return <div className="app-shell">
    <header className="topbar"><a className="brand" href="#top"><span className="brand-mark"><Leaf size={19}/></span><span>ghee<span className="gold">vision</span><small>INTELLIGENCE FOR EVERYDAY FOOD</small></span></a><nav><a href="#how">How it works</a><a href="#science">Model approach</a><a href="#about">About</a></nav><div className="top-status"><i className={status.ready ? 'dot online' : 'dot'}/>{status.ready ? 'Model online' : 'Model setup'}</div></header>
    <main id="top">
      <section className="hero"><div className="hero-copy"><div className="eyebrow"><Sparkles size={14}/> COMPUTER VISION · FOOD ANALYSIS</div><h1>See the surface.<br/><em>Understand the sheen.</em></h1><p className="hero-lead">A computer-vision workspace designed to analyse visible ghee application on chapati — one image at a time.</p><div className="hero-pills"><span><ShieldCheck size={15}/> Image-first analysis</span><span><Cpu size={15}/> Deep learning pipeline</span></div></div><div className="hero-art"><div className="halo halo-one"/><div className="halo halo-two"/><div className="roti"><div className="roti-edge"/><i/><b/><span/><strong/></div><div className="art-tag"><span className="pulse"/> VISUAL SURFACE ANALYSIS</div><div className="art-caption">GHEEVISION / CV-01</div></div></section>
      <section className="workspace"><div className="section-heading"><div><div className="eyebrow">01 / LIVE WORKSPACE</div><h2>Analyse a chapati</h2><p>Upload a clear, close-up photograph with the chapati filling most of the frame.</p></div><div className="secure-note"><ShieldCheck size={16}/> Image processed by your API</div></div>
        <div className="work-grid"><div className="upload-card"><div className="card-top"><div><span className="step-label">INPUT IMAGE</span><h3>Upload photograph</h3></div><span className="file-limit">JPG · PNG · WEBP / 10 MB</span></div>
          {!preview ? <button className="dropzone" onClick={() => inputRef.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files?.[0]) }}><span className="upload-icon"><UploadCloud size={25}/></span><strong>Drop your image here</strong><span>or <u>browse files</u> from your device</span><small><Camera size={13}/> Use a well-lit, top-view chapati photo</small></button> : <div className="preview-wrap"><img src={preview} alt="Selected chapati"/><button className="remove-image" onClick={reset} aria-label="Remove image"><X size={16}/></button><div className="preview-label"><FileImage size={14}/>{file?.name}</div></div>}
          <input ref={inputRef} hidden type="file" accept="image/jpeg,image/png,image/webp" onChange={e => choose(e.target.files?.[0])}/>
          <div className="upload-actions"><button className="secondary-btn" onClick={() => inputRef.current?.click()}><ImagePlus size={16}/>{preview ? 'Change image' : 'Choose image'}</button><button className="primary-btn" disabled={!file || busy || !status.ready} onClick={analyze}>{busy ? <><LoaderCircle className="spin" size={16}/> Analysing…</> : <>Analyse image <ArrowUpRight size={16}/></>}</button></div>
          {!status.ready && <div className="inline-note"><CircleHelp size={16}/><span><b>Model not ready.</b> {status.message} The interface is ready; verified training data and model weights are still required.</span></div>}
          {error && <div className="error-note">{error}</div>}
        </div>
        <div className="result-card"><div className="card-top"><div><span className="step-label">ANALYSIS OUTPUT</span><h3>Prediction summary</h3></div><span className="result-icon"><Activity size={17}/></span></div>
          {result ? <div className="result-content"><div className="prediction-kicker">PREDICTED VISUAL CLASS</div><div className="prediction-name">{result.label}</div><div className="confidence-row"><span>Model confidence</span><b>{Math.round(result.confidence * 100)}%</b></div><div className="confidence-track"><i style={{width: `${result.confidence * 100}%`}}/></div><div className="prob-title">CLASS PROBABILITIES</div>{classes.map(c => <div className="prob-row" key={c}><span>{c}</span><div className="mini-track"><i style={{width: `${(result.probabilities?.[c] || 0) * 100}%`}}/></div><b>{Math.round((result.probabilities?.[c] || 0) * 100)}%</b></div>)}<p className="disclaimer">{result.disclaimer}</p></div> : <div className="empty-result"><div className="empty-orbit"><Gauge size={28}/></div><strong>Your result will appear here</strong><span>Upload an image and run analysis to view the predicted visual class and class probabilities.</span><div className="empty-foot"><span><Clock3 size={13}/> Awaiting image</span><span><BadgeCheck size={13}/> Confidence report</span></div></div>}
        </div></div>
      </section>
      <section className="how-section" id="how"><div className="eyebrow">02 / THE WORKFLOW</div><h2>From photograph to insight.</h2><p className="section-sub">A transparent pipeline with each stage designed to be testable and replaceable.</p><div className="steps"><article><span>01</span><Camera/><h3>Capture</h3><p>Upload a sharp, well-lit chapati image with minimal obstruction.</p></article><article><span>02</span><ChartNoAxesColumn/><h3>Pre-process</h3><p>Validate the image, standardise dimensions and prepare model input.</p></article><article><span>03</span><Cpu/><h3>Classify</h3><p>A trained ResNet-18 estimates the visible surface-appearance category.</p></article><article><span>04</span><FlaskConical/><h3>Review</h3><p>Inspect class probabilities and evaluate predictions against verified labels.</p></article></div></section>
      <section className="science-section" id="science"><div><div className="eyebrow">03 / MODEL APPROACH</div><h2>Built for clarity,<br/><em>not false certainty.</em></h2><p>GheeVision is designed as a two-part computer-vision system. The first milestone classifies a close-up chapati image. A dedicated chapati detector for mixed-thali photographs will be added only after we have properly annotated detection data.</p><div className="science-callout"><ShieldCheck size={19}/><span><b>Scientific limitation</b>This model estimates visible sheen and surface appearance. An RGB image cannot directly measure the actual grams of ghee absorbed into a chapati.</span></div></div><div className="class-panel"><span className="step-label">TARGET LABELS</span>{[['01','No Ghee','Dry / minimal visible sheen'],['02','Light Ghee','Mild, localised sheen'],['03','Moderate Ghee','Clearly visible glossy areas'],['04','Heavy Ghee','Strong sheen / visible deposits']].map(x=><div className="class-line" key={x[0]}><span>{x[0]}</span><div><b>{x[1]}</b><small>{x[2]}</small></div><ChevronRight size={16}/></div>)}</div></section>
      <section className="about-strip" id="about"><div><div className="eyebrow">04 / PROJECT STATUS</div><h2>Honest progress. Reliable results.</h2><p>The frontend and API scaffold are built. The classifier remains disabled until the dataset is labelled and model training is complete.</p></div><div className="status-stack"><div><i className="dot online"/><span>React interface</span><b>Ready</b></div><div><i className="dot online"/><span>FastAPI service</span><b>Scaffolded</b></div><div><i className="dot pending"/><span>Verified dataset</span><b>Pending</b></div><div><i className="dot pending"/><span>Trained classifier</span><b>Pending</b></div></div></section>
    </main><footer><a className="brand footer-brand" href="#top"><span className="brand-mark"><Leaf size={17}/></span><span>ghee<span className="gold">vision</span><small>INTELLIGENCE FOR EVERYDAY FOOD</small></span></a><span>Educational computer-vision prototype · v1.0</span><span>© GheeVision AI</span></footer>
  </div>
}

createRoot(document.getElementById('root')).render(<React.StrictMode><App/></React.StrictMode>)
