export async function* readChatEvents(body: ReadableStream<Uint8Array>) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      let separator = /\r?\n\r?\n/.exec(buffer)
      while (separator) {
        const frame = buffer.slice(0, separator.index)
        buffer = buffer.slice(separator.index + separator[0].length)
        const lines = frame.split(/\r?\n/)
        const event = lines.find((line) => line.startsWith('event:'))?.slice(6).trim()
        const data = lines.filter((line) => line.startsWith('data:')).map((line) => line.slice(5).replace(/^ /, ''))
        if (event && data.length) yield { event, data: JSON.parse(data.join('\n')) as unknown }
        separator = /\r?\n\r?\n/.exec(buffer)
      }
    }
  } finally {
    try {
      await reader.cancel()
    } catch {
      // A failed or disconnected stream is already closed.
    } finally {
      reader.releaseLock()
    }
  }
}
