function mount(script: HTMLScriptElement) {
  const store = script.dataset.storeId || 'tienda-demo'
  if (!/^[A-Za-z0-9_-]{1,120}$/.test(store)) return

  const title = script.dataset.title || 'Asistente de compras'
  const url = new URL(`/embed/${store}`, script.src)
  url.searchParams.set('title', title)
  const desktop = window.matchMedia('(min-width: 768px) and (hover: hover) and (pointer: fine)')

  const host = document.createElement('div')
  host.id = 'shopping-assistant-widget'
  const shadow = host.attachShadow({ mode: 'open' })
  const styles = document.createElement('style')
  styles.textContent = `
    :host { all: initial; color-scheme: light }
    .widget { position: fixed; z-index: 1000; right: max(16px, env(safe-area-inset-right)); bottom: max(16px, env(safe-area-inset-bottom)); display: grid; justify-items: end; gap: 10px }
    button { min-height: 46px; padding: 0 24px; border: 0; border-radius: 12px; display: inline-flex; align-items: center; gap: 8px; cursor: pointer; color: #fff; background: #222528; font: 650 14px/1.5 system-ui, sans-serif; box-shadow: 0 4px 14px #181b1f2e }
    button:hover { background: #3a3f45 }
    button:focus-visible { outline: 2px solid #222528; outline-offset: 3px }
    svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round }
    iframe, .loading { width: min(370px, calc(100vw - 32px)); height: min(510px, calc(100dvh - 88px)); border: 1px solid #e1e3e6; border-radius: 16px; background: #fff; box-shadow: 0 14px 40px #181b1f24 }
    iframe { display: block }
    iframe[hidden] { position: absolute; top: 0; visibility: hidden; pointer-events: none }
    .loading { display: grid; place-items: center; margin: 0; color: #222528; font: 14px/1.5 system-ui, sans-serif }
    .loading[hidden] { display: none }
  `
  const widget = document.createElement('div')
  widget.className = 'widget'
  const launcher = document.createElement('button')
  launcher.type = 'button'
  launcher.setAttribute('aria-expanded', 'false')
  launcher.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H5l1.7-3.7A7.5 7.5 0 1 1 20 11.5Z"/><path d="M9 11.5h6"/></svg> Asistente'
  const frame = document.createElement('iframe')
  frame.id = 'shopping-assistant-panel'
  frame.title = title
  frame.hidden = true
  launcher.setAttribute('aria-controls', frame.id)
  const loading = document.createElement('p')
  loading.className = 'loading'
  loading.setAttribute('role', 'status')
  loading.textContent = 'Cargando asistente…'
  loading.hidden = true

  let open = false
  let loaded = false
  let dismissed = false

  function renderVisibility() {
    frame.hidden = !open || !loaded
    loading.hidden = !open || loaded
    launcher.setAttribute('aria-expanded', String(open))
  }

  function close() {
    open = false
    dismissed = true
    renderVisibility()
    launcher.focus()
  }

  function revealPanel() {
    if (loaded) return
    loaded = true
    renderVisibility()
    if (open) frame.focus()
  }

  frame.addEventListener('load', revealPanel)
  launcher.addEventListener('click', () => {
    if (open) {
      close()
      return
    }
    open = true
    renderVisibility()
    if (loaded) frame.focus()
  })
  window.addEventListener('message', (event) => {
    if (event.origin !== url.origin || event.source !== frame.contentWindow) return
    if (event.data?.type === 'shopping-assistant:close') close()
    if (event.data?.type === 'shopping-assistant:ready') {
      revealPanel()
      if (desktop.matches && !open && !dismissed) {
        open = true
        renderVisibility()
      }
    }
  })

  frame.src = url.href
  widget.append(loading, frame, launcher)
  shadow.append(styles, widget)
  document.body.append(host)
}

const script = document.currentScript
if (script instanceof HTMLScriptElement && !document.getElementById('shopping-assistant-widget')) mount(script)
