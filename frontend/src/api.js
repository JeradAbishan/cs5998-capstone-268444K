export async function api(path, options = {}) {
  let response
  try {
    response = await fetch('/api' + path, {
      ...options, headers: { 'Content-Type': 'application/json', ...options.headers },
    })
  } catch {
    throw new Error('Cannot reach the legal research service. Check your connection and try again.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok || data === null) {
    const detail = data?.detail
    throw new Error(typeof detail === 'string' ? detail : Array.isArray(detail)
      ? detail.map(item => item.msg).join('. ')
      : 'The legal research service is unavailable. Check that FastAPI is running.')
  }
  return data
}
