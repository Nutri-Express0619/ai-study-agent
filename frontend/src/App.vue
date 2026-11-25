
<script setup>
import { ref, computed, onMounted, nextTick, watch } from 'vue'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import hljs from 'highlight.js/lib/common'
import 'highlight.js/styles/github-dark.css'

import {
  getSessions,
  getSessionMessages,
  createSession as createRemoteSession,
  deleteSession as deleteRemoteSession,
  streamMessage,
  updateSession
} from './api'

// Markdown 配置
marked.setOptions({
  breaks: true,
  gfm: true
})

// 所有会话
const sessions = ref([])

// 当前选中的会话 ID
const activeSessionId = ref(null)

// 输入框内容
const inputMessage = ref('')

// 重命名状态
const editingSessionId = ref(null)
const editingTitle = ref('')

// 加载状态
const isLoading = ref(false)
const isSending = ref(false)

// 当前流式请求的取消控制器
let activeAbortController = null

// 后端连接状态：null=检测中，true=已连接，false=连接失败
const backendConnected = ref(null)

// 聊天区域 DOM
const chatContentRef = ref(null)

// 是否允许自动滚动
const shouldAutoScroll = ref(true)

// 最近一次成功复制的 AI 消息 ID
const copiedMessageId = ref(null)

// 会话搜索关键词
const sessionSearch = ref('')

// 将 Markdown 转换为安全 HTML
function renderMarkdown(content) {
  const html = marked.parse(content || '')
  return DOMPurify.sanitize(html)
}

// 高亮聊天区域中的代码块
async function highlightCode() {
  // 等待 Vue 完成 DOM 更新
  await nextTick()

  const container = chatContentRef.value

  if (!container) return

  const codeBlocks = container.querySelectorAll('pre code')

  codeBlocks.forEach(block => {
    // 已经高亮过的代码块不重复处理
    if (block.dataset.highlighted === 'yes') {
      return
    }

    // 执行语法高亮
    hljs.highlightElement(block)

    // 添加复制代码按钮
    const pre = block.closest('pre')

    if (pre && !pre.querySelector('.code-copy-button')) {
      const button = document.createElement('button')

      button.type = 'button'
      button.className = 'code-copy-button'
      button.textContent = '复制代码'
      button.setAttribute('aria-label', '复制代码')

      button.addEventListener('click', async (event) => {
        event.stopPropagation()

        try {
          await navigator.clipboard.writeText(block.textContent || '')

          button.textContent = '已复制'
          button.classList.add('copied')

          window.setTimeout(() => {
            button.textContent = '复制代码'
            button.classList.remove('copied')
          }, 1500)

        } catch (error) {
          console.error('复制代码失败：', error)

          button.textContent = '复制失败'

          window.setTimeout(() => {
            button.textContent = '复制代码'
          }, 1500)
        }
      })

      pre.appendChild(button)
    }
  })
}

// 复制 AI 回答
async function copyAnswer(content, messageId) {
  try {
    await navigator.clipboard.writeText(content || '')

    copiedMessageId.value = messageId

    window.setTimeout(() => {
      if (copiedMessageId.value === messageId) {
        copiedMessageId.value = null
      }
    }, 1500)

  } catch (error) {
    console.error('复制 AI 回答失败：', error)
    alert('复制失败，请检查浏览器剪贴板权限。')
  }
}

// 判断用户是否已经滚动到聊天区域底部
function isNearBottom(container) {
  const distance =
    container.scrollHeight -
    container.scrollTop -
    container.clientHeight

  return distance <= 80
}

// 监听用户滚动行为
function handleChatScroll() {
  const container = chatContentRef.value

  if (!container) return

  shouldAutoScroll.value = isNearBottom(container)
}

// 自动滚动到聊天区域底部
async function scrollToBottom(
  sessionId = activeSessionId.value,
  force = false
) {
  await nextTick()

  if (activeSessionId.value !== sessionId) return

  const container = chatContentRef.value

  if (!container) return

  if (force) {
    shouldAutoScroll.value = true
  }

  if (!shouldAutoScroll.value) return

  container.scrollTop = container.scrollHeight
}

// 会话列表：置顶优先，同组内按最近活跃时间倒序
const sortedSessions = computed(() => {
  function timeValue(value) {
    const timestamp = Date.parse(value || '')
    return Number.isNaN(timestamp) ? 0 : timestamp
  }

  return [...sessions.value].sort((a, b) => {
    const pinnedDiff = Number(b.pinned) - Number(a.pinned)

    if (pinnedDiff !== 0) {
      return pinnedDiff
    }

    return (
      timeValue(b.updatedAt || b.createdAt) -
      timeValue(a.updatedAt || a.createdAt)
    )
  })
})

// 根据会话标题实时筛选
const filteredSessions = computed(() => {
  const keyword = sessionSearch.value.trim().toLocaleLowerCase()

  if (!keyword) return sortedSessions.value

  return sortedSessions.value.filter(session => {
    return (session.title || '').toLocaleLowerCase().includes(keyword)
  })
})

// 当前选中的会话
const activeSession = computed(() => {
  return sessions.value.find(
    session => session.id === activeSessionId.value
  )
})

// 当前会话的消息
const messages = computed(() => {
  return activeSession.value?.messages || []
})

// 监听消息变化，在 DOM 更新后执行代码高亮
watch(
  messages,
  async () => {
    await highlightCode()
  },
  {
    flush: 'post'
  }
)

// 将后端会话数据转换为前端格式
function formatSession(session) {
  return {
    id: session.session_id,
    title: session.title || '新对话',
    messages: [],
    pinned: Boolean(session.pinned),
    createdAt: session.created_at || null,
    updatedAt: session.updated_at || null
  }
}

// 会话列表的本地缓存
const SESSION_CACHE_KEY = 'ai-study-agent-sessions'

// 从浏览器读取缓存的会话列表
function loadCachedSessions() {
  try {
    const cached = localStorage.getItem(SESSION_CACHE_KEY)

    if (!cached) return []

    const parsed = JSON.parse(cached)

    if (!Array.isArray(parsed)) return []

    return parsed
      .filter(session => session && typeof session.id === 'string')
      .map(session => ({
        id: session.id,
        title: session.title || '新对话',
        messages: [],
        pinned: Boolean(session.pinned),
        createdAt: session.createdAt || null,
        updatedAt: session.updatedAt || null
      }))

  } catch (error) {
    console.error('读取本地会话缓存失败：', error)
    return []
  }
}

// 会话列表变化时，只缓存基本信息，不缓存聊天消息
watch(
  () => sessions.value.map(session => ({
    id: session.id,
    title: session.title,
    pinned: session.pinned,
    createdAt: session.createdAt,
    updatedAt: session.updatedAt
  })),
  cachedSessions => {
    try {
      localStorage.setItem(
        SESSION_CACHE_KEY,
        JSON.stringify(cachedSessions)
      )
    } catch (error) {
      console.error('保存本地会话缓存失败：', error)
    }
  }
)

// 根据第一条用户消息生成会话标题
function generateSessionTitle(content) {
  const title = (content || '').trim()

  if (!title) return '新对话'

  return title.length > 15
    ? title.slice(0, 15) + '...'
    : title
}

// 恢复指定会话的历史消息
async function restoreSessionMessages(session) {
  try {
    const response = await getSessionMessages(session.id)

    const history = response.data.messages || []

    // 过滤 system 消息，只恢复用户和 AI 的对话
    const visibleMessages = history.filter(message => {
      return (
        message.role === 'user' ||
        message.role === 'assistant'
      )
    })

    session.messages = visibleMessages.map((message, index) => ({
      id: `${session.id}-${index}`,
      role: message.role,
      content: message.content || '',
      streaming: false
    }))

    // 只有数据库标题仍为默认标题时，才自动生成标题
    const firstUserMessage = visibleMessages.find(
      message => message.role === 'user'
    )

    if (
      session.title === '新对话' &&
      firstUserMessage
    ) {
      const generatedTitle = generateSessionTitle(
        firstUserMessage.content
      )

      session.title = generatedTitle

      // 将恢复出的自动标题同步到数据库
      try {
        await updateSession(session.id, {
          title: generatedTitle
        })
      } catch (error) {
        console.error('自动标题同步失败：', error)
      }
    }

    console.log(
      `会话历史恢复成功：${session.id}，消息数量：${session.messages.length}`
    )

  } catch (error) {
    console.error(`恢复会话历史失败：${session.id}`, error)
    session.messages = []
  }
}

// 从后端加载会话
async function loadSessions() {
  isLoading.value = true

  // 先读取本地缓存，避免后端断开时会话列表消失
  const cachedSessions = loadCachedSessions()

  if (cachedSessions.length > 0) {
    sessions.value = cachedSessions
    activeSessionId.value = cachedSessions[0].id
  }

  try {
    // 后端正常时，以数据库数据为准
    const response = await getSessions()
    backendConnected.value = true

    const remoteSessions = response.data.sessions || []

    sessions.value = remoteSessions.map(formatSession)

    // 数据库中没有会话时展示空态，由用户主动新建
    if (sessions.value.length === 0) {
      activeSessionId.value = null
      return
    }

    // 加载所有会话的历史消息
    await Promise.all(
      sessions.value.map(session => restoreSessionMessages(session))
    )

    // 默认选中第一个会话
    activeSessionId.value = sessions.value[0].id

    await scrollToBottom(sessions.value[0].id, true)

  } catch (error) {
    console.error('加载会话失败：', error)
    backendConnected.value = false

    // 后端不可用时，保留本地缓存的会话列表
    if (cachedSessions.length > 0) {
      console.warn('当前使用本地缓存的会话列表')
    }

  } finally {
    isLoading.value = false
  }
}

// 页面加载时执行
onMounted(() => {
  loadSessions()
})

// 会话操作失败：区分连接失败、会话不存在和服务端错误
function getSessionActionFailure(error) {
  if (!error?.response) {
    return {
      message: '无法连接后端服务，请检查 FastAPI 是否正常运行。',
      offline: true
    }
  }

  const status = error.response.status
  const detail = error.response.data?.detail
  const detailMessage =
    typeof detail === 'string' ? detail : detail?.message

  if (status === 404) {
    return {
      message: detailMessage || '会话不存在，可能已被删除。',
      missing: true
    }
  }

  if (status >= 500) {
    return {
      message: detailMessage || `后端服务异常（HTTP ${status}）。`
    }
  }

  return {
    message: detailMessage || `请求失败（HTTP ${status}）。`
  }
}

// 新建会话
async function createSession() {
  try {
    const response = await createRemoteSession()

    // 后端请求成功，更新连接状态
    backendConnected.value = true

    const newSession = formatSession(response.data)

    sessions.value.unshift(newSession)
    activeSessionId.value = newSession.id

    await scrollToBottom(newSession.id, true)

  } catch (error) {
    console.error('创建会话失败：', error)

    const failure = getSessionActionFailure(error)
    backendConnected.value = !failure.offline

    alert(failure.message)
  }
}

// 切换会话
async function switchSession(sessionId) {
  activeSessionId.value = sessionId

  await scrollToBottom(sessionId, true)
}
// 删除会话
async function deleteSession(sessionId) {
  // 正在生成的会话不允许删除
  const targetSession = sessions.value.find(
    session => session.id === sessionId
  )

  if (targetSession?.messages.some(message => message.streaming)) {
    alert('该会话正在生成回答，请等待生成结束后再删除。')
    return
  }

  try {
    await deleteRemoteSession(sessionId)

    // 后端请求成功，更新连接状态
    backendConnected.value = true

    const index = sessions.value.findIndex(
      session => session.id === sessionId
    )

    if (index !== -1) {
      sessions.value.splice(index, 1)
    }

    if (activeSessionId.value === sessionId) {
      if (sessions.value.length > 0) {
        activeSessionId.value = sessions.value[0].id
        await scrollToBottom(sessions.value[0].id, true)
      } else {
        activeSessionId.value = null
      }
    }

  } catch (error) {
    console.error('删除会话失败：', error)

    const failure = getSessionActionFailure(error)
    backendConnected.value = !failure.offline

    // 会话已经不存在时，按删除成功处理，保持本地列表一致
    if (failure.missing) {
      const index = sessions.value.findIndex(
        session => session.id === sessionId
      )

      if (index !== -1) {
        sessions.value.splice(index, 1)
      }

      if (activeSessionId.value === sessionId) {
        activeSessionId.value =
          sessions.value.length > 0 ? sessions.value[0].id : null
      }

      return
    }

    alert(failure.message)
  }
}

// 开始重命名
function startRename(session) {
  editingSessionId.value = session.id
  editingTitle.value = session.title
}

// 保存重命名
async function saveRename(session) {
  if (editingSessionId.value !== session.id) return

  const newTitle = editingTitle.value.trim()

  // 先结束编辑状态，避免 Enter 和 blur 重复提交
  editingSessionId.value = null
  editingTitle.value = ''

  if (!newTitle) {
    return
  }

  if (newTitle === session.title) {
    return
  }

  try {
    await updateSession(session.id, {
      title: newTitle
    })

    // 后端请求成功，更新连接状态
    backendConnected.value = true

    session.title = newTitle

    console.log('会话标题保存成功：', newTitle)

  } catch (error) {
    console.error('保存会话标题失败：', error)

    const failure = getSessionActionFailure(error)
    backendConnected.value = !failure.offline

    if (failure.missing) {
      await loadSessions()
      return
    }

    alert(failure.message)
  }
}

// 取消重命名
function cancelRename() {
  editingSessionId.value = null
  editingTitle.value = ''
}

// 置顶或取消置顶
async function togglePin(session) {
  const newPinned = !session.pinned

  try {
    await updateSession(session.id, {
      pinned: newPinned
    })

    // 后端请求成功，更新连接状态
    backendConnected.value = true

    session.pinned = newPinned

    console.log(
      newPinned ? '会话已置顶' : '已取消会话置顶',
      session.id
    )

  } catch (error) {
    console.error('更新会话置顶状态失败：', error)

    const failure = getSessionActionFailure(error)
    backendConnected.value = !failure.offline

    if (failure.missing) {
      await loadSessions()
      return
    }

    alert(failure.message)
  }
}

// ============================
// 流式发送消息
// ============================

// 流式请求的最长等待时间（与 axios 实例保持一致）
const STREAM_TIMEOUT = 300000

async function sendMessage() {
  const content = inputMessage.value.trim()

  if (!content || isSending.value || !activeSession.value) {
    return
  }

  const currentSession = activeSession.value

  // 重发前清除上一次失败的消息，避免同一条提问在界面上重复出现
  currentSession.messages = currentSession.messages.filter(
    message => !message.failed
  )

  // 判断是否为第一条用户消息
  const isFirstMessage = currentSession.messages.length === 0

  const userMessage = {
    id: `${Date.now()}-user`,
    role: 'user',
    content,
    streaming: false,
    failed: false
  }

  const assistantMessage = {
    id: `${Date.now()}-assistant`,
    role: 'assistant',
    content: '',
    streaming: true,
    failed: false,
    statusText: ''
  }

  currentSession.messages.push(userMessage, assistantMessage)

  // 如果是第一条消息，自动生成并保存会话标题
  if (isFirstMessage) {
    const generatedTitle = generateSessionTitle(content)

    currentSession.title = generatedTitle

    try {
      await updateSession(currentSession.id, {
        title: generatedTitle
      })

      console.log('自动生成的会话标题已保存：', generatedTitle)

    } catch (error) {
      console.error('自动保存会话标题失败：', error)
    }
  }

  inputMessage.value = ''
  isSending.value = true

  await scrollToBottom(currentSession.id, true)

  const controller = new AbortController()

  activeAbortController = controller

  let abortReason = null

  const timeoutId = window.setTimeout(() => {
    abortReason = 'timeout'
    controller.abort()
  }, STREAM_TIMEOUT)

  try {
    let doneReceived = false

    // 调用 SSE 流式接口
    await streamMessage(
      currentSession.id,
      content,

      // 接收后端推送的事件
      async (event) => {

        // 1. 收到 token：追加文本
        if (event.type === 'token') {
          assistantMessage.statusText = ''
          assistantMessage.content += event.content || ''

          await scrollToBottom(currentSession.id)
        }

        // 2. 收到阶段提示：展示当前执行阶段
        else if (event.type === 'stage') {
          assistantMessage.statusText = event.message || ''

          await scrollToBottom(currentSession.id)
        }

        // 3. 收到 reset：清空当前回答
        else if (event.type === 'reset') {
          assistantMessage.content = ''

          await scrollToBottom(currentSession.id)
        }

        // 4. 收到 done：使用最终完整回答
        else if (event.type === 'done') {
          doneReceived = true

          assistantMessage.content =
            event.answer || assistantMessage.content

          assistantMessage.streaming = false
          assistantMessage.statusText = ''

          // 后端正常完成回答
          backendConnected.value = true

          // 更新最近活跃时间，列表可按活跃顺序重排
          currentSession.updatedAt = new Date().toISOString()

          console.log('AI 流式回答完成：', event.source)

          await scrollToBottom(currentSession.id)
        }

        // 5. 收到 error：抛出异常
        else if (event.type === 'error') {
          const streamError = new Error(
            event.message || 'AI 助手执行失败。'
          )

          // 后端是否已把已生成内容保存为对话记录
          streamError.partial = Boolean(event.partial)

          throw streamError
        }
      },

      controller.signal
    )

    // SSE 结束但没有收到 done，说明响应不完整
    if (!doneReceived) {
      throw new Error('流式连接结束，但没有收到完成事件。')
    }

    assistantMessage.streaming = false

    // 回答完成后执行 Markdown 代码高亮
    await highlightCode()

    await scrollToBottom(currentSession.id)

  } catch (error) {
    console.error('流式发送消息失败：', error)

    const hadContentBeforeError = Boolean(assistantMessage.content)

    assistantMessage.streaming = false
    assistantMessage.statusText = ''

    if (error.name === 'AbortError') {
      const reason = abortReason === 'timeout'
        ? '请求超时（5 分钟），已停止生成。'
        : '已停止生成。'

      assistantMessage.content = assistantMessage.content
        ? `${assistantMessage.content}\n\n> ${reason}`
        : `> ${reason}`

    } else {
      // 网络连接错误
      if (error instanceof TypeError) {
        backendConnected.value = false
      }

      assistantMessage.content =
        assistantMessage.content
          ? assistantMessage.content + '\n\n> 回答生成中断：' + error.message
          : '消息发送失败：' + error.message
    }

    // 后端已保存部分回答时保留这条记录，否则标记失败供重发时清理
    const partialPersisted =
      error.partial === true ||
      (error.name === 'AbortError' && hadContentBeforeError)

    if (!partialPersisted) {
      userMessage.failed = true
      assistantMessage.failed = true

      // 失败后恢复用户输入，方便直接重试
      if (!inputMessage.value) {
        inputMessage.value = content
      }
    }

    await highlightCode()
    await scrollToBottom(currentSession.id)

  } finally {
    window.clearTimeout(timeoutId)

    if (activeAbortController === controller) {
      activeAbortController = null
    }

    // 无论成功还是失败，都恢复发送状态
    isSending.value = false
  }
}

// 用户主动停止生成
function stopGeneration() {
  if (activeAbortController) {
    activeAbortController.abort()
  }
}
</script>

<template>
  <div class="app-container">

    <!-- 左侧会话栏 -->
    <aside class="sidebar">
      <h2>AI Study Agent</h2>

      <button
        class="new-chat-button"
        @click="createSession"
      >
        + 新建会话
      </button>

      <div class="conversation-list">
        <p class="sidebar-label">最近会话</p>

        <input
          v-model="sessionSearch"
          class="session-search-input"
          type="text"
          placeholder="搜索会话..."
          aria-label="搜索会话标题"
        />

        <p v-if="isLoading">
          正在加载会话...
        </p>

        <p
          v-else-if="sessions.length === 0"
          class="session-search-empty"
        >
          还没有会话，点击上方「新建会话」开始。
        </p>

        <p
          v-else-if="filteredSessions.length === 0 && sessionSearch.trim()"
          class="session-search-empty"
        >
          没有找到匹配的会话
        </p>

        <div
          v-for="session in filteredSessions"
          :key="session.id"
          class="conversation-item"
          :class="{
            active: activeSessionId === session.id,
            pinned: session.pinned
          }"
          @click="switchSession(session.id)"
        >
          <input
            v-if="editingSessionId === session.id"
            v-model="editingTitle"
            class="rename-input"
            maxlength="40"
            autofocus
            @click.stop
            @keyup.enter.stop="saveRename(session)"
            @keyup.esc.stop="cancelRename"
            @blur="saveRename(session)"
          />

          <span
            v-else
            class="conversation-title"
          >
            {{ session.title }}
          </span>

          <div
            v-if="editingSessionId !== session.id"
            class="session-actions"
            @click.stop
          >
            <button
              class="session-action-button"
              :class="{ 'is-pinned': session.pinned }"
              :title="session.pinned ? '取消置顶' : '置顶会话'"
              @click="togglePin(session)"
            >
              {{ session.pinned ? '★' : '☆' }}
            </button>

            <button
              class="session-action-button"
              title="重命名"
              @click="startRename(session)"
            >
              ✎
            </button>

            <button
              class="session-action-button delete-button"
              title="删除会话"
              @click="deleteSession(session.id)"
            >
              ×
            </button>
          </div>
        </div>
      </div>

      <div class="sidebar-footer">
        AI Study Agent v1.0
      </div>
    </aside>

    <!-- 右侧聊天区域 -->
    <main class="chat-container">

      <header class="chat-header">
        <h3>AI Study Agent</h3>
      </header>

      <div
        v-if="backendConnected === false"
        class="backend-warning"
      >
        <span class="warning-icon">⚠</span>
        后端服务连接失败，请检查 FastAPI 是否正常运行（localhost:8000）。
        当前显示的是本地缓存的会话列表。
      </div>

      <section
        class="chat-content"
        ref="chatContentRef"
        @scroll="handleChatScroll"
      >

        <div
          v-if="messages.length === 0"
          class="welcome-message"
        >
          <h1>
            {{ sessions.length === 0 ? '还没有会话' : '有什么可以帮你？' }}
          </h1>
          <p>
            {{
              sessions.length === 0
                ? '请先在左侧新建一个会话。'
                : '开始一段新的学习对话吧。'
            }}
          </p>
        </div>

        <div
          v-else
          class="message-list"
        >

          <div
            v-for="message in messages"
            :key="message.id"
            class="message-row"
            :class="
              message.role === 'user'
                ? 'user-row'
                : 'assistant-row'
            "
          >

            <div
              v-if="message.role === 'user'"
              class="user-message"
            >
              {{ message.content }}
            </div>

            <div
              v-else
              class="assistant-message-wrapper"
            >
              <div
                v-if="message.content"
                class="assistant-message markdown-body"
                v-html="renderMarkdown(message.content)"
              ></div>

              <div
                v-else-if="message.streaming"
                class="assistant-message thinking-indicator"
              >
                {{ message.statusText || 'AI 正在思考中...' }}
              </div>

              <span
                v-if="message.streaming && message.content"
                class="streaming-cursor"
              ></span>

              <button
                v-if="message.content && !message.streaming"
                class="answer-copy-button"
                type="button"
                @click="copyAnswer(message.content, message.id)"
              >
                {{ copiedMessageId === message.id ? '已复制' : '复制回答' }}
              </button>
            </div>
          </div>

        </div>
      </section>

      <footer class="chat-input-area">
        <div class="input-box">

          <input
            v-model="inputMessage"
            type="text"
            placeholder="输入你的问题（最多 1000 字）..."
            maxlength="1000"
            :disabled="isSending"
            @keyup.enter="sendMessage"
          />

          <span class="input-counter">
            {{ inputMessage.length }}/1000
          </span>

          <button
            v-if="!isSending"
            :disabled="!inputMessage.trim()"
            @click="sendMessage"
          >
            发送
          </button>

          <button
            v-else
            type="button"
            class="stop-button"
            @click="stopGeneration"
          >
            停止生成
          </button>

        </div>
      </footer>

    </main>
  </div>
</template>

<style scoped>
/* 后端连接异常提示 */
.backend-warning {
  padding: 10px 16px;
  background: #fff3cd;
  color: #856404;
  border-bottom: 1px solid #ffe69c;
  font-size: 13px;
  line-height: 1.5;
}

.warning-icon {
  margin-right: 6px;
}

/* 会话搜索框 */
.session-search-input {
  box-sizing: border-box;
  width: 100%;
  margin: 8px 0 12px;
  padding: 9px 11px;
  border: 1px solid rgba(128, 128, 128, 0.3);
  border-radius: 7px;
  outline: none;
  background: rgba(128, 128, 128, 0.08);
  color: inherit;
  font: inherit;
  font-size: 13px;
}

.session-search-input:focus {
  border-color: #3984d6;
}

.session-search-empty {
  padding: 12px 4px;
  color: #888;
  font-size: 13px;
  text-align: center;
}

/* Markdown 内容基础排版 */
.markdown-body {
  line-height: 1.75;
  overflow-wrap: anywhere;
  text-align: left;
}

/* 标题 */
.markdown-body :deep(h1),
.markdown-body :deep(h2),
.markdown-body :deep(h3),
.markdown-body :deep(h4) {
  margin: 16px 0 10px;
  line-height: 1.4;
  font-weight: 600;
}

.markdown-body :deep(h1) {
  font-size: 1.5em;
}

.markdown-body :deep(h2) {
  font-size: 1.3em;
}

.markdown-body :deep(h3) {
  font-size: 1.15em;
}

/* 段落 */
.markdown-body :deep(p) {
  margin: 8px 0;
}

/* 列表 */
.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  padding-left: 24px;
  margin: 8px 0;
}

.markdown-body :deep(li) {
  margin: 4px 0;
}

/* 行内代码 */
.markdown-body :deep(code) {
  padding: 2px 5px;
  border-radius: 4px;
  background: rgba(128, 128, 128, 0.16);
  color: #24292f;
  font-family: Consolas, Monaco, monospace;
  font-size: 0.9em;
}

/* 代码块 */
.markdown-body :deep(pre) {
  position: relative;
  margin: 12px 0;
  padding: 42px 14px 14px;
  border-radius: 8px;
  overflow-x: auto;
  background: #0d1117;
  color: #c9d1d9;
}

/* 代码块基础文字样式 */
.markdown-body :deep(pre code),
.markdown-body :deep(pre code.hljs) {
  display: block;
  padding: 0;
  background: transparent;
  color: #e6edf3;
  font-size: 0.9em;
  line-height: 1.6;
  white-space: pre;
  font-family: Consolas, Monaco, monospace;
}

/* 语法高亮颜色 */
.markdown-body :deep(pre .hljs-comment),
.markdown-body :deep(pre .hljs-quote) {
  color: #8b949e;
}

.markdown-body :deep(pre .hljs-keyword),
.markdown-body :deep(pre .hljs-selector-tag),
.markdown-body :deep(pre .hljs-literal) {
  color: #ff7b72;
}

.markdown-body :deep(pre .hljs-string),
.markdown-body :deep(pre .hljs-doctag) {
  color: #a5d6ff;
}

.markdown-body :deep(pre .hljs-number),
.markdown-body :deep(pre .hljs-built_in),
.markdown-body :deep(pre .hljs-attr) {
  color: #79c0ff;
}

.markdown-body :deep(pre .hljs-title),
.markdown-body :deep(pre .hljs-function) {
  color: #d2a8ff;
}

.markdown-body :deep(pre .hljs-variable),
.markdown-body :deep(pre .hljs-params) {
  color: inherit;
}

/* 引用 */
.markdown-body :deep(blockquote) {
  margin: 12px 0;
  padding: 4px 12px;
  border-left: 3px solid #888;
  opacity: 0.85;
}

/* 表格 */
.markdown-body :deep(table) {
  display: block;
  width: 100%;
  margin: 12px 0;
  border-collapse: collapse;
  overflow-x: auto;
}

.markdown-body :deep(th),
.markdown-body :deep(td) {
  padding: 8px 12px;
  border: 1px solid rgba(128, 128, 128, 0.35);
  text-align: left;
}

.markdown-body :deep(th) {
  font-weight: 600;
}

/* 分割线 */
.markdown-body :deep(hr) {
  margin: 16px 0;
  border: none;
  border-top: 1px solid rgba(128, 128, 128, 0.35);
}

/* 图片 */
.markdown-body :deep(img) {
  max-width: 100%;
  height: auto;
  border-radius: 6px;
}

/* 链接 */
.markdown-body :deep(a) {
  color: #3984d6;
  text-decoration: underline;
}

/* 代码块复制按钮 */
.markdown-body :deep(.code-copy-button) {
  position: absolute;
  top: 8px;
  right: 8px;
  padding: 4px 10px;
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 5px;
  background: #21262d;
  color: #c9d1d9;
  font-size: 12px;
  cursor: pointer;
  transition: background 0.2s, color 0.2s;
}

.markdown-body :deep(.code-copy-button:hover) {
  background: #30363d;
  color: #ffffff;
}

.markdown-body :deep(.code-copy-button.copied) {
  color: #7ee787;
}

/* AI 回答复制按钮 */
.assistant-message-wrapper {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  max-width: min(85%, 900px);
}

.assistant-message-wrapper .assistant-message {
  max-width: 100%;
}

/* 思考状态 */
.thinking-indicator {
  color: #888;
  opacity: 0.85;
}

/* 流式输出光标 */
.streaming-cursor {
  display: inline-block;
  width: 7px;
  height: 17px;
  margin-left: 4px;
  vertical-align: middle;
  background: currentColor;
  animation: cursor-blink 1s steps(2, start) infinite;
}

@keyframes cursor-blink {
  to {
    visibility: hidden;
  }
}

.answer-copy-button {
  align-self: flex-start;
  margin: 6px 0 0 4px;
  padding: 4px 10px;
  border: 1px solid rgba(128, 128, 128, 0.3);
  border-radius: 5px;
  background: transparent;
  color: inherit;
  font-size: 12px;
  cursor: pointer;
  opacity: 0.75;
}

.answer-copy-button:hover {
  opacity: 1;
  background: rgba(128, 128, 128, 0.12);
}

/* 输入字数提示 */
.input-counter {
  align-self: center;
  margin-right: 10px;
  color: #9aa0a6;
  font-size: 11px;
  white-space: nowrap;
}

/* 停止生成按钮 */
.stop-button {
  background: #dc2626;
}

.stop-button:hover:not(:disabled) {
  background: #b91c1c;
}

@media (max-width: 640px) {
  .input-counter {
    display: none;
  }
}
</style>
