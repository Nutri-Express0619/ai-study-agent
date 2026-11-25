
import axios from 'axios'

// 创建 Axios 实例
const request = axios.create({
  baseURL: '/api',
  timeout: 300000,
})

// 获取所有会话
export function getSessions() {
  return request.get('/sessions')
}

// 创建新会话
export function createSession() {
  return request.post('/sessions')
}

// 删除会话
export function deleteSession(sessionId) {
  return request.delete(`/sessions/${sessionId}`)
}

// 获取指定会话的聊天记录
export function getSessionMessages(sessionId) {
  return request.get(`/sessions/${sessionId}/messages`)
}

// 更新会话标题、置顶状态
export function updateSession(sessionId, payload) {
  return request.patch(`/sessions/${sessionId}`, payload)
}

// 普通发送消息
export function sendMessage(sessionId, question) {
  return request.post(`/sessions/${sessionId}/chat`, {
    question,
  })
}

// ============================
// SSE 流式发送消息
// ============================

export async function streamMessage(
  sessionId,
  question,
  onEvent,
  signal,
) {
  const response = await fetch(
    `/api/sessions/${sessionId}/chat/stream`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream',
      },
      body: JSON.stringify({
        question,
      }),
      signal,
    },
  )

  // 检查 HTTP 状态
  if (!response.ok) {
    let message = `请求失败：HTTP ${response.status}`

    try {
      const data = await response.json()

      if (typeof data.detail === 'string') {
        message = data.detail
      } else if (Array.isArray(data.detail)) {
        // Pydantic 校验错误：detail 是数组
        const details = data.detail
          .map(item => item?.msg)
          .filter(Boolean)

        if (details.length > 0) {
          message = details.join('；')
        }
      } else if (data.detail?.message) {
        message = data.detail.message
      }
    } catch {
      // 响应不是 JSON 时，保留默认错误信息
    }

    throw new Error(message)
  }

  if (!response.body) {
    throw new Error('浏览器不支持读取流式响应')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')

  let buffer = ''
  let dataLines = []

  // 解析一条完整 SSE 事件
  async function dispatchEvent() {
    if (dataLines.length === 0) {
      return
    }

    const data = dataLines.join('\n')
    dataLines = []

    let event

    try {
      event = JSON.parse(data)
    } catch (error) {
      console.error('SSE 事件解析失败：', error, data)
      throw new Error('服务器返回了无法解析的 SSE 数据')
    }

    // 等待异步事件处理完成
    if (typeof onEvent === 'function') {
      await onEvent(event)
    }
  }

  // 处理一行 SSE 数据
  async function processLine(line) {
    // 空行代表一个 SSE 事件结束
    if (line === '') {
      await dispatchEvent()
      return
    }

    // 忽略 SSE 注释行
    if (line.startsWith(':')) {
      return
    }

    // 提取 data 字段
    if (line.startsWith('data:')) {
      let value = line.slice(5)

      if (value.startsWith(' ')) {
        value = value.slice(1)
      }

      dataLines.push(value)
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read()

      if (done) {
        break
      }

      // 将二进制数据转换为 UTF-8 文本
      buffer += decoder.decode(value, {
        stream: true,
      })

      // 按 SSE 行分割
      const lines = buffer.split(/\r\n|\n|\r/)

      // 最后一段可能还不完整，留到下一次读取
      buffer = lines.pop() ?? ''

      for (const line of lines) {
        await processLine(line)
      }
    }

    // 处理最后剩余的数据
    buffer += decoder.decode()

    if (buffer.length > 0) {
      await processLine(buffer)
    }

    // 处理最后一个未结束的事件
    await dispatchEvent()

  } catch (error) {
    if (error.name === 'AbortError') {
      throw error
    }

    console.error('SSE 流式请求失败：', error)
    throw error

  } finally {
    reader.releaseLock()
  }
}
