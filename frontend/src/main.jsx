import React, { useEffect, useId, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './style.css'

const accepted = /\.(wav|mp3|m4a|aac|flac|ogg|opus|mp4|mov|mkv|webm|avi|wma)$/i
const complete = ['completed', 'done', 'succeeded']
const failed = ['failed', 'error']
const recentJobKey = 'recap-studio:last-job'
const microphoneWaitMs = 30_000
const stages = {
  queued: 'В очереди', preparing: 'Подготовка записи', processing: 'Обработка записи',
  transcribing: 'Транскрибация', transcription: 'Транскрибация',
  aligning: 'Уточняем временные метки', diarizing: 'Определяем спикеров',
  analyzing: 'Анализ встречи', analysis: 'Анализ встречи',
  compiling: 'Формируем протокол',
}

async function request(path, options) {
  const response = await fetch(path, options)
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const error = new Error(typeof payload?.detail === 'string' ? payload.detail : `Ошибка сервера (${response.status})`)
    error.status = response.status
    throw error
  }
  if (!payload) throw new Error('Сервер вернул пустой ответ')
  return payload
}

function time(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0))
  const minutes = String(Math.floor(total / 60) % 60).padStart(2, '0')
  const rest = String(total % 60).padStart(2, '0')
  return total >= 3600 ? `${Math.floor(total / 3600)}:${minutes}:${rest}` : `${minutes}:${rest}`
}

function Wave({ className = '' }) {
  return <span className={`wave ${className}`} aria-hidden="true"><i /><i /><i /><i /><i /></span>
}

function Choice({ label, options, value, onChange, name, disabled, className = '' }) {
  const id = useId()
  const root = useRef(null)
  const highlighted = useRef(null)
  const [activeIndex, setActiveIndex] = useState(null)
  const selectedIndex = Math.max(0, options.findIndex(option => option.value === value))
  const open = !disabled && activeIndex !== null
  const index = open ? Math.min(activeIndex, options.length - 1) : selectedIndex

  useEffect(() => {
    if (!open) return
    function closeOutside(event) {
      if (!root.current?.contains(event.target)) setActiveIndex(null)
    }
    document.addEventListener('pointerdown', closeOutside)
    return () => document.removeEventListener('pointerdown', closeOutside)
  }, [open])

  useEffect(() => {
    if (disabled) setActiveIndex(null)
  }, [disabled])

  useEffect(() => {
    if (open) highlighted.current?.scrollIntoView({ block: 'nearest' })
  }, [open, index])

  function choose(option) {
    onChange(option.value)
    setActiveIndex(null)
  }

  function handleKey(event) {
    switch (event.key) {
      case 'ArrowDown':
      case 'ArrowUp':
        event.preventDefault()
        setActiveIndex(open ? Math.max(0, Math.min(options.length - 1, index + (event.key === 'ArrowDown' ? 1 : -1))) : selectedIndex)
        break
      case 'Home':
      case 'End':
        if (!open) break
        event.preventDefault()
        setActiveIndex(event.key === 'Home' ? 0 : options.length - 1)
        break
      case 'Enter':
      case ' ':
        event.preventDefault()
        if (open) choose(options[index])
        else setActiveIndex(selectedIndex)
        break
      case 'Escape':
        if (!open) break
        event.preventDefault()
        setActiveIndex(null)
        break
      case 'Tab':
        if (open) choose(options[index])
        break
    }
  }

  return <div className={`choice ${className}`} ref={root}>
    <label id={`${id}-label`} htmlFor={`${id}-control`}>{label}</label>
    {name && <input type="hidden" name={name} value={value} disabled={disabled} />}
    <button type="button" role="combobox" className="choice-control" id={`${id}-control`}
      aria-labelledby={`${id}-label`} aria-expanded={open}
      aria-controls={`${id}-list`} aria-activedescendant={open ? `${id}-option-${index}` : undefined}
      disabled={disabled} onClick={() => setActiveIndex(open ? null : selectedIndex)}
      onKeyDown={handleKey} onBlur={() => setActiveIndex(null)}>
      <span>{options[selectedIndex].label}</span>
    </button>
    <ul className="choice-menu" role="listbox" id={`${id}-list`} aria-labelledby={`${id}-label`} hidden={!open}>
      {options.map((option, position) => <li key={option.value} role="option" id={`${id}-option-${position}`}
        aria-selected={selectedIndex === position} className={index === position ? 'highlighted' : ''}
        ref={index === position ? highlighted : null} onMouseDown={event => event.preventDefault()}
        onClick={() => choose(option)}>
        {option.label}
      </li>)}
    </ul>
  </div>
}

function microphoneError(error) {
  if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
    return 'Разрешите доступ к микрофону для этого сайта в браузере и проверьте разрешения в системе.'
  }
  if (error.name === 'NotFoundError' || error.name === 'OverconstrainedError') {
    return 'Микрофон не найден. Подключите микрофон или выберите другое устройство и повторите запись.'
  }
  if (error.name === 'NotReadableError' || error.name === 'AbortError' || /could not start audio source/i.test(error.message)) {
    return 'Не удалось запустить микрофон. Выберите другой вход, закройте приложения, которые могут его использовать, или откройте сайт в Chrome или Edge.'
  }
  return 'Не удалось записать звук с микрофона. Повторите попытку.'
}

function releaseMicrophone(session) {
  clearTimeout(session.startTimer)
  if (session.recorder) {
    session.recorder.ondataavailable = null
    session.recorder.onstop = null
    session.recorder.onerror = null
  }
  session.stream?.getTracks().forEach(track => track.stop())
}

function useMicrophone(onFile, setError) {
  const active = useRef(null)
  const [state, setState] = useState('idle')
  const [elapsed, setElapsed] = useState(0)
  const [devices, setDevices] = useState([])
  const [deviceId, setDeviceId] = useState('')

  useEffect(() => {
    if (state !== 'recording') return
    const started = Date.now()
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 250)
    return () => clearInterval(timer)
  }, [state])

  useEffect(() => () => {
    const session = active.current
    active.current = null
    if (session) releaseMicrophone(session)
  }, [])

  useEffect(() => {
    const mediaDevices = navigator.mediaDevices
    if (!mediaDevices?.enumerateDevices) return
    let mounted = true
    async function updateDevices() {
      const listed = await mediaDevices.enumerateDevices().catch(() => null)
      if (!mounted || !listed) return
      const microphones = listed.filter(device => device.kind === 'audioinput' && device.deviceId && device.deviceId !== 'default')
      setDevices(microphones)
      setDeviceId(current => microphones.some(device => device.deviceId === current) ? current : '')
    }
    updateDevices()
    mediaDevices.addEventListener('devicechange', updateDevices)
    return () => {
      mounted = false
      mediaDevices.removeEventListener('devicechange', updateDevices)
    }
  }, [state])

  function finish(session) {
    if (active.current !== session) return
    active.current = null
    releaseMicrophone(session)
    setState('idle')
  }

  async function record() {
    const current = active.current
    if (current) {
      if (current.phase === 'recording' && current.recorder.state === 'recording') {
        current.phase = 'stopping'
        setState('stopping')
        try {
          current.recorder.stop()
        } catch (error) {
          finish(current)
          setError(microphoneError(error))
        }
      }
      return
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('Запись с микрофона доступна в поддерживаемом браузере через HTTPS или localhost.')
      return
    }
    const session = { phase: 'starting' }
    active.current = session
    setError('')
    setState('starting')
    session.startTimer = setTimeout(() => {
      if (active.current !== session || session.phase !== 'starting') return
      finish(session)
      setError('Браузер не ответил на запрос доступа к микрофону. Проверьте разрешение для сайта или откройте его в Chrome или Edge.')
    }, microphoneWaitMs)
    try {
      const audio = deviceId ? { deviceId: { exact: deviceId } } : true
      session.stream = await navigator.mediaDevices.getUserMedia({ audio })
      clearTimeout(session.startTimer)
      if (active.current !== session) {
        releaseMicrophone(session)
        return
      }
      const recorder = new MediaRecorder(session.stream)
      session.recorder = recorder
      const chunks = []
      recorder.ondataavailable = ({ data }) => { if (data.size) chunks.push(data) }
      recorder.onerror = ({ error }) => {
        if (active.current !== session) return
        finish(session)
        setError(microphoneError(error || {}))
      }
      recorder.onstop = () => {
        if (active.current !== session) return
        finish(session)
        if (!chunks.length) {
          setError('Запись пуста. Попробуйте записать ещё раз.')
          return
        }
        const type = recorder.mimeType || chunks[0].type || 'audio/webm'
        const extension = type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm'
        onFile(new File(chunks, `recording-${Date.now()}.${extension}`, { type }))
      }
      recorder.start()
      session.phase = 'recording'
      setElapsed(0)
      setState('recording')
    } catch (error) {
      if (active.current !== session) return
      finish(session)
      setError(microphoneError(error))
    }
  }

  return { state, elapsed, record, devices, deviceId, setDeviceId }
}

function Result({ job, onUpdate, mediaType }) {
  const [view, setView] = useState('summary')
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [mediaError, setMediaError] = useState(false)
  const media = useRef(null)
  const endpoint = `/api/jobs/${encodeURIComponent(job.id)}`
  const speakers = [...new Set(job.transcript?.map(line => line.speaker_id).filter(Boolean))]
  const isVideo = mediaType ? mediaType.startsWith('video/') : /\.(mp4|mov|mkv|avi)$/i.test(job.filename)
  const Player = isVideo ? 'video' : 'audio'
  const tabs = [
    ['summary', 'Итоги'], ['transcript', 'Расшифровка'], ['report', 'Протокол'],
  ]

  async function saveSpeakers(event) {
    event.preventDefault()
    const mapping = Object.fromEntries(new FormData(event.currentTarget))
    for (const id of speakers) mapping[id] = mapping[id].trim()
    setSaving(true)
    setSaveError('')
    try {
      onUpdate(await request(`${endpoint}/speakers`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mapping }),
      }))
    } catch (error) {
      setSaveError(error.message)
    } finally {
      setSaving(false)
    }
  }

  return <section className="result panel" aria-labelledby="result-heading">
    <div className="result-head">
      <div><h2 id="result-heading">Итоги встречи</h2><p>{job.filename}</p></div>
      {job.report_md && <div className="exports" aria-label="Скачать протокол">
        {['md', 'docx', 'pdf'].map(format => <a key={format} className="button secondary"
          href={`${endpoint}/export/${format}`} download>{format.toUpperCase()} ↓</a>)}
      </div>}
    </div>
    <nav className="tabs" aria-label="Представление результатов">
      {tabs.map(([id, label]) => <button key={id} type="button" className={view === id ? 'active' : ''}
        aria-pressed={view === id} onClick={() => setView(id)}>{label}</button>)}
    </nav>
    {view === 'summary' && <div className="summary">
      {job.summary && <p className="summary-text">{job.summary}</p>}
      <div className="result-grid">
        {[
          ['Темы', job.topics?.map(topic => typeof topic === 'string' ? topic : `${time(topic.start)} · ${topic.title}`)],
          ['Решения', job.decisions], ['Задачи', job.tasks], ['Открытые вопросы', job.open_questions],
        ].map(([title, items]) => <section key={title} className="detail">
          <h3>{title}</h3>
          {items?.length ? <ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul> : <p>Нет данных</p>}
        </section>)}
      </div>
    </div>}
    <div hidden={view !== 'transcript'} className="transcript">
      <Player controls preload="none" src={`${endpoint}/media`} ref={media}
        aria-label="Запись встречи" onError={() => setMediaError(true)} />
      {mediaError && <p className="alert" role="status">Браузер не смог воспроизвести запись.</p>}
      {speakers.length > 0 && <details className="speaker-settings">
        <summary>Имена спикеров</summary>
        <form className="speaker-form" onSubmit={saveSpeakers}>
          <div className="settings">{speakers.map(id => <label key={id}>{id}
            <input name={id} type="text" defaultValue={job.speaker_mapping?.[id] || ''} placeholder="Имя спикера"
              disabled={saving} />
          </label>)}</div>
          <button className="button secondary" disabled={saving}>{saving ? 'Сохраняем…' : 'Сохранить имена'}</button>
          {saveError && <p className="alert" role="alert">{saveError}</p>}
        </form>
      </details>}
      {job.transcript?.length ? job.transcript.map((line, index) => <div className="segment" key={index}>
        <button type="button" className="timestamp" disabled={mediaError} onClick={() => {
          media.current.currentTime = Number(line.start) || 0
          media.current.play().catch(() => {})
        }} aria-label={`Воспроизвести с ${time(line.start)}`}>{time(line.start)}–{time(line.end)}</button>
        <div>{line.speaker && <strong>{line.speaker}</strong>}<p>{line.text}</p></div>
      </div>) : <p>Расшифровка пуста.</p>}
    </div>
    {view === 'report' && <article className="report">
      {job.report_md ? <Markdown remarkPlugins={[remarkGfm]}>{job.report_md}</Markdown> : <p>Протокол пуст.</p>}
    </article>}
  </section>
}

function App() {
  const [file, setFile] = useState(null)
  const [language, setLanguage] = useState('')
  const [job, setJob] = useState(null)
  const [sending, setSending] = useState(false)
  const [health, setHealth] = useState('checking')
  const [error, setError] = useState('')
  const [pollError, setPollError] = useState('')
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef(null)
  const jobId = job?.id
  const status = job?.status
  const done = complete.includes(status)
  const busy = sending || Boolean(jobId && !done && !failed.includes(status))
  const { state: micState, elapsed, record, devices, deviceId, setDeviceId } = useMicrophone(selectFile, setError)
  const recording = micState !== 'idle'
  const percent = Math.max(0, Math.min(100, Math.round(Number(job?.progress) || 0)))

  useEffect(() => {
    if (health !== 'online') return
    const id = window.localStorage.getItem(recentJobKey)
    if (!id) return
    const controller = new AbortController()
    request(`/api/jobs/${encodeURIComponent(id)}`, { signal: controller.signal })
      .then(restored => {
        if (!controller.signal.aborted && window.localStorage.getItem(recentJobKey) === id) setJob(restored)
      })
      .catch(error => {
        if (controller.signal.aborted) return
        if (error.status === 404) window.localStorage.removeItem(recentJobKey)
        else setError('Не удалось восстановить последнее задание. Проверьте соединение и обновите страницу.')
      })
    return () => controller.abort()
  }, [health])

  useEffect(() => {
    const controller = new AbortController()
    const check = () => request('/api/health', { signal: controller.signal })
      .then(() => setHealth('online'), () => { if (!controller.signal.aborted) setHealth('offline') })
    check()
    const timer = setInterval(check, 15000)
    return () => { clearInterval(timer); controller.abort() }
  }, [])

  useEffect(() => {
    if (!jobId || complete.includes(status) || failed.includes(status)) return
    const controller = new AbortController()
    let timer
    async function poll() {
      try {
        const next = await request(`/api/jobs/${encodeURIComponent(jobId)}`, { signal: controller.signal })
        if (controller.signal.aborted) return
        setPollError('')
        setJob(next)
      } catch {
        if (!controller.signal.aborted) setPollError('Связь с сервером прервана. Повторяем запрос…')
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500)
    }
    poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [jobId, status])

  function selectFile(next) {
    if (!next) return
    if (!next.size || (!accepted.test(next.name) && !/^(audio|video)\//.test(next.type))) {
      setError('Выберите непустой аудио- или видеофайл.')
      return
    }
    setFile(next)
    setError('')
    setJob(null)
    window.localStorage.removeItem(recentJobKey)
  }

  async function submit(event) {
    event.preventDefault()
    if (!file || busy || recording) return
    const form = new FormData(event.currentTarget)
    form.set('file', file)
    for (const optional of ['meeting_date', 'language']) {
      if (!form.get(optional)) form.delete(optional)
    }
    form.set('reduce_noise', form.has('reduce_noise') ? 'true' : 'false')
    setSending(true)
    setError('')
    setPollError('')
    setJob(null)
    try {
      const result = await request('/api/jobs', { method: 'POST', body: form })
      if (!result.id) throw new Error('Сервер не вернул идентификатор обработки.')
      window.localStorage.setItem(recentJobKey, result.id)
      setJob({ ...result, status: result.status || 'queued' })
    } catch (error) {
      setError(error.message)
    } finally {
      setSending(false)
    }
  }

  return <>
    <header className="topbar">
      <div className="topbar-inner">
        <a href="/" className="brand"><Wave />Recap Studio</a>
        <span className={`health ${health}`} role="status"><i />{
          { checking: 'Проверяем соединение', online: 'Сервер подключён', offline: 'Сервер недоступен' }[health]
        }</span>
      </div>
    </header>
    <main>
      <section className="hero" aria-labelledby="main-heading">
        <div className="hero-mark"><Wave /></div>
        <h1 id="main-heading">От записи <em>к итогам</em></h1>
        <p>Загрузите аудио или видео либо запишите встречу с микрофона. Получите расшифровку, решения и задачи.</p>
      </section>
      <form className="panel capture" onSubmit={submit}>
        <div className="capture-heading"><h2>Новая встреча</h2></div>
        <input type="file" hidden ref={fileInput} accept="audio/*,video/*,.mkv,.opus,.flac"
          onChange={event => { selectFile(event.target.files[0]); event.target.value = '' }} />
        <div className="sources">
          <button type="button" className={`source upload ${dragging ? 'dragging' : ''}`} disabled={busy || recording}
            onClick={() => fileInput.current.click()}
            onDragOver={event => { event.preventDefault(); if (!busy && !recording) setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={event => {
              event.preventDefault()
              setDragging(false)
              if (!busy && !recording) selectFile(event.dataTransfer.files[0])
            }}>
            <span className="source-icon" aria-hidden="true">↑</span>
            <strong>Загрузить файл</strong><small>Выберите или перетащите аудио или видео</small>
          </button>
          <button type="button" className={`source ${recording ? 'recording' : ''}`}
            disabled={busy || micState === 'starting' || micState === 'stopping'} onClick={record}>
            <span className="source-icon"><Wave /></span>
            <strong>{{
              idle: 'Записать с микрофона', starting: 'Подключаем микрофон',
              recording: 'Остановить запись', stopping: 'Сохраняем запись',
            }[micState]}</strong><small>{micState === 'recording' ? time(elapsed) : 'Запись прямо в браузере'}</small>
          </button>
        </div>
        {file && <div className="file-row"><span>{file.name}</span>
          <small>{(file.size / 1024 ** 2).toLocaleString('ru', { maximumFractionDigits: 2 })} МБ</small>
          <button type="button" aria-label="Удалить выбранный файл" disabled={busy || recording}
            onClick={() => { setFile(null); setError('') }}>×</button>
        </div>}
        {devices.length > 1 && <Choice label="Микрофон" className="microphone-picker"
          value={deviceId} onChange={setDeviceId} disabled={busy || recording}
          options={[
            { value: '', label: 'Системный микрофон' },
            ...devices.map((device, index) => ({ value: device.deviceId, label: device.label || `Микрофон ${index + 1}` })),
          ]} />}
        <div className="meeting-settings" role="group" aria-label="Настройки встречи">
          <label>Дата встречи<input name="meeting_date" type="date" disabled={busy} /></label>
          <Choice label="Язык записи" name="language" value={language} onChange={setLanguage} disabled={busy}
            options={[
              { value: '', label: 'Автоматически' },
              { value: 'ru', label: 'Русский' },
              { value: 'en', label: 'Английский' },
            ]} />
          <label className="noise-setting"><input name="reduce_noise" type="checkbox" disabled={busy} />
            <span className="noise-switch" aria-hidden="true" />Шумоподавление
          </label>
        </div>
        <div className="capture-footer"><button className="button primary" disabled={!file || busy || recording}>
          {sending ? 'Загружаем…' : 'Обработать запись'} <span aria-hidden="true">→</span>
        </button></div>
        {(error || failed.includes(status)) && <p className="alert" role="alert">{error || job.error || 'Ошибка обработки записи.'}</p>}
        {busy && jobId && <div className="progress">
          <div role="status"><span>{stages[job.stage] || stages[status] || 'Обработка записи'}</span><span>{percent}%</span></div>
          <progress aria-label="Ход обработки" value={percent} max="100" />
          {pollError && <p className="alert" role="alert">{pollError}</p>}
        </div>}
      </form>
      {done && <Result key={jobId} job={job} mediaType={job.media_type || file?.type}
        onUpdate={updated => setJob(current => current?.id === updated.id ? updated : current)} />}
    </main>
  </>
}

createRoot(document.getElementById('root')).render(<App />)
