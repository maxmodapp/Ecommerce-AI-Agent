import { type FormEvent, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import Markdown from 'react-markdown'
import { readChatEvents } from './chatStream'
import css from './widget.css?inline'

type Product = {
  id: string
  name: string
  description: string | null
  product_url: string | null
  images: string[]
}

type ReplyBlock = { type: 'text' | 'product'; text: string; product_id: string | null }

type Attachments = {
  products: Product[]
  sources: { title: string; source_url: string | null }[]
  blocks?: ReplyBlock[]
}

type ChatReply = Attachments & { answer: string }
type Message = Attachments & { id: string; role: string; content: string; sequence?: number }
type Conversation = { conversation_id: string | null; messages: Message[]; has_older: boolean }
type Outgoing = { id: string; text: string }

const store = location.pathname.split('/').at(-1) ?? ''
const title = new URLSearchParams(location.search).get('title')?.slice(0, 120) || 'Asistente de compras'
const answerElements = ['p', 'strong', 'em', 'ol', 'ul', 'li', 'br', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'blockquote', 'pre', 'code']

class ChatError extends Error {
  constructor(readonly status: number, detail: string) { super(detail) }
}

async function postResponse(path: string, body: object, token?: string | null, accept?: string) {
  const headers = new Headers({ 'Content-Type': 'application/json' })
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (accept) headers.set('Accept', accept)
  const response = await fetch(`/api/v1${path}`, { method: 'POST', headers, body: JSON.stringify(body) })
  if (!response.ok) {
    const detail = await response.json().then((body) => body.detail).catch(() => undefined)
    throw new ChatError(response.status, typeof detail === 'string' ? detail : 'El asistente no pudo responder. Probá de nuevo.')
  }
  return response
}

async function post<T>(path: string, body: object, token?: string | null) {
  const response = await postResponse(path, body, token)
  return { data: await response.json() as T, token: response.headers.get('X-Chat-Session') }
}

async function postChat(
  body: object, token: string | null, onUpdate: (event: 'status' | 'delta', text: string) => void,
): Promise<ChatReply> {
  const response = await postResponse('/chat', body, token, 'text/event-stream')
  if (!response.headers.get('Content-Type')?.startsWith('text/event-stream')) {
    return await response.json() as ChatReply
  }
  if (response.body) {
    for await (const { event, data } of readChatEvents(response.body)) {
      if (event === 'done') return data as ChatReply
      if (event === 'error') {
        const { status, detail } = data as { status: number; detail: string }
        throw new ChatError(status, detail)
      }
      if ((event === 'status' || event === 'delta') && typeof data === 'string') onUpdate(event, data)
    }
  }
  throw new Error('Se interrumpió la respuesta. Volvé a enviar tu pregunta.')
}

function errorText(error: unknown) {
  if (error instanceof TypeError) return 'No pudimos conectar con el asistente. Probá de nuevo.'
  return error instanceof Error ? error.message : 'El asistente no pudo responder.'
}

function webUrl(value: string | null | undefined) {
  if (!value) return undefined
  try {
    const url = new URL(value)
    if (url.protocol === 'https:' || url.protocol === 'http:') return url.href
  } catch {
    return undefined
  }
}

function ProductCard({ product }: { product: Product }) {
  const image = product.images.map(webUrl).find(Boolean)
  const [failedImage, setFailedImage] = useState<string>()
  const link = webUrl(product.product_url)

  return (
    <li className="product">
      {image && image !== failedImage && (
        <img src={image} alt={product.name} loading="lazy" onError={() => setFailedImage(image)} />
      )}
      <div className="product-copy">
        {link ? <a href={link} target="_blank" rel="noopener noreferrer">{product.name} ↗</a> : <strong>{product.name}</strong>}
        {product.description && <p>{product.description}</p>}
      </div>
    </li>
  )
}

function MessageItem({ message }: { message: Message }) {
  if (message.role === 'user') return <p className="question">{message.content}</p>
  const productsById = new Map(message.products.map((product) => [product.id, product]))
  const blocks = message.blocks?.map((block) => {
    const product = block.type === 'product' && block.product_id
      ? productsById.get(block.product_id)
      : undefined
    if (product) productsById.delete(product.id)
    return { text: block.text, product }
  }) ?? [{ text: message.content, product: undefined }]
  const alternatives = [...productsById.values()]
  return (
    <article className="reply">
      {blocks.map(({ text, product }, index) => (
        <div className="reply-block" key={index}>
          <div className="answer">
            <Markdown skipHtml allowedElements={answerElements} unwrapDisallowed>{text}</Markdown>
          </div>
          {product && <ul className="products" aria-label="Producto mencionado">
            <ProductCard product={product} />
          </ul>}
        </div>
      ))}
      {!!alternatives.length && (
        <ul className="products" aria-label="Productos encontrados">
          {alternatives.map((product) => <ProductCard key={product.id} product={product} />)}
        </ul>
      )}
      {!!message.sources.length && (
        <ul className="sources" aria-label="Fuentes de la tienda">
          {message.sources.map((source) => {
            const link = webUrl(source.source_url)
            return <li key={JSON.stringify([source.title, source.source_url])}>
              {link ? <a href={link} target="_blank" rel="noopener noreferrer">{source.title} ↗</a> : source.title}
            </li>
          })}
        </ul>
      )}
    </article>
  )
}

function Widget() {
  const [input, setInput] = useState('')
  const [history, setHistory] = useState<Message[]>([])
  const [loading, setLoading] = useState(true)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState('')
  const [pending, setPending] = useState<Outgoing | null>(null)
  const [draft, setDraft] = useState('')
  const [progress, setProgress] = useState('Preparando tu respuesta…')
  const [hasOlder, setHasOlder] = useState(false)
  const [loadingOlder, setLoadingOlder] = useState(false)
  const [olderError, setOlderError] = useState('')
  const conversationId = useRef<string | null>(null)
  const memoryToken = useRef<string | null>(null)
  const outgoing = useRef<Outgoing | null>(null)
  const submitting = useRef(false)
  const field = useRef<HTMLInputElement>(null)
  const messages = useRef<HTMLDivElement>(null)
  const previousScroll = useRef<{ top: number; height: number } | null>(null)

  async function resume(inMemory = false) {
    const { data, token } = await post<Conversation>('/conversations/resume', {
      store_public_id: store,
      ...(inMemory ? { in_memory: true } : {}),
    })
    if (inMemory && !token) throw new Error('No pudimos iniciar la sesión del chat.')
    conversationId.current = data.conversation_id
    memoryToken.current = token
    setHistory(data.messages)
    setHasOlder(data.has_older)
    setOlderError('')
  }

  async function loadHistory() {
    setLoading(true)
    setError('')
    try {
      await resume()
      setReady(true)
    } catch (failure) {
      setReady(false)
      setError(errorText(failure))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void loadHistory() }, [])
  useEffect(() => {
    if (!ready) return
    if (document.hasFocus()) field.current?.focus()
    if (window.parent !== window) window.parent.postMessage({ type: 'shopping-assistant:ready' }, '*')
  }, [ready])
  useLayoutEffect(() => {
    const list = messages.current
    if (!list) return
    const previous = previousScroll.current
    previousScroll.current = null
    list.scrollTop = previous ? previous.top + list.scrollHeight - previous.height : list.scrollHeight
  }, [history, pending, draft, progress, error])

  async function loadOlder() {
    const before = history[0]?.sequence
    if (loadingOlder || !hasOlder || !conversationId.current || before === undefined) return
    setLoadingOlder(true)
    setOlderError('')
    try {
      const { data } = await post<Conversation>('/conversations/resume', {
        store_public_id: store, conversation_id: conversationId.current, before_sequence: before,
      }, memoryToken.current)
      if (messages.current) previousScroll.current = {
        top: messages.current.scrollTop, height: messages.current.scrollHeight,
      }
      setHistory((current) => [...data.messages, ...current])
      setHasOlder(data.has_older)
    } catch (failure) {
      setOlderError(errorText(failure))
    } finally {
      setLoadingOlder(false)
    }
  }

  async function createConversation() {
    try {
      return (await post<{ conversation_id: string }>('/conversations', {}, memoryToken.current)).data.conversation_id
    } catch (failure) {
      if (!(failure instanceof ChatError) || failure.status !== 401 || memoryToken.current) throw failure
      await resume(true)
      return (await post<{ conversation_id: string }>('/conversations', {}, memoryToken.current)).data.conversation_id
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const text = input.trim()
    if (!text || !ready || submitting.current) return

    const message = outgoing.current?.text === text ? outgoing.current : { id: crypto.randomUUID(), text }
    outgoing.current = message
    submitting.current = true
    setInput('')
    setError('')
    setPending(message)
    setDraft('')
    setProgress('Preparando tu respuesta…')

    try {
      conversationId.current ??= await createConversation()
      const reply = await postChat({
        conversation_id: conversationId.current,
        client_message_id: message.id,
        message: text,
      }, memoryToken.current, (kind, content) => {
        if (kind === 'delta') setDraft((current) => current + content)
        else if (content === 'tools') {
          setDraft('')
          setProgress('Consultando información de la tienda…')
        }
      })

      setHistory((current) => [
        ...current,
        { id: message.id, role: 'user', content: text, products: [], sources: [] },
        { id: `${message.id}:reply`, role: 'assistant', content: reply.answer, products: reply.products, sources: reply.sources, blocks: reply.blocks },
      ])
      outgoing.current = null
    } catch (failure) {
      setInput((current) => current || text)
      setError(errorText(failure))
      if (failure instanceof ChatError && failure.status === 401) setReady(false)
    } finally {
      setPending(null)
      setDraft('')
      submitting.current = false
      field.current?.focus()
    }
  }

  function close() { window.parent.postMessage({ type: 'shopping-assistant:close' }, '*') }

  return (
    <section className="panel" aria-labelledby="assistant-title" onKeyDown={(event) => {
      if (event.key === 'Escape') close()
    }}>
      <header>
        <span className="avatar" aria-hidden="true">
          <svg viewBox="0 0 24 24"><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H5l1.7-3.7A7.5 7.5 0 1 1 20 11.5Z" /><path d="M9 11.5h6" /></svg>
        </span>
        <h2 id="assistant-title">{title}</h2>
        {window.parent !== window && <button className="close" type="button" onClick={close} aria-label="Cerrar asistente">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 6 12 12M18 6 6 18" /></svg>
        </button>}
      </header>
      <div className="messages" ref={messages} role="log" aria-label="Conversación">
        {hasOlder && <button className="older" type="button" disabled={loadingOlder} onClick={() => void loadOlder()}>
          {loadingOlder ? 'Cargando…' : 'Ver mensajes anteriores'}
        </button>}
        {olderError && <p className="error">{olderError}</p>}
        {ready && !pending && !history.length && <div className="welcome">
          <p>¿Qué estás buscando?</p>
          <span>Preguntame por productos, talles o políticas de la tienda.</span>
        </div>}
        {history.map((message) => <MessageItem key={message.id} message={message} />)}
        {pending && <p className="question">{pending.text}</p>}
        {loading && <p className="status">Cargando conversación…</p>}
        {pending && !draft && <p className="status">{progress}</p>}
        {pending && draft && <div aria-hidden="true">
          <MessageItem message={{ id: `${pending.id}:draft`, role: 'assistant', content: draft, products: [], sources: [] }} />
        </div>}
        {error && <p className="error">{error}</p>}
        {!ready && !loading && <button className="send" type="button" onClick={loadHistory}>Volver a conectar</button>}
      </div>
      <form onSubmit={submit}>
        <input ref={field} aria-label="Tu pregunta" placeholder="Escribí tu pregunta…"
          value={input} maxLength={1500} onChange={(event) => setInput(event.target.value)} />
        <button className="send" type="submit" disabled={!ready || !!pending || !input.trim()}>Enviar</button>
      </form>
    </section>
  )
}

const mount = document.getElementById('chat')
if (mount) {
  const styles = document.createElement('style')
  styles.textContent = css
  document.head.append(styles)
  createRoot(mount).render(<Widget />)
}
