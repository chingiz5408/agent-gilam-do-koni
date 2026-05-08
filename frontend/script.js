const API_BASE = "http://localhost:8000";
let currentUserId = "guest";
let isStreaming = false;

const chatMessages = document.getElementById("chat-messages");
const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");
const msgCountEl = document.getElementById("msg-count");
const redisStatusEl = document.getElementById("redis-status");

async function checkHealth() {
    try {
        const res = await fetch(`${API_BASE}/health`);
        const data = await res.json();
        redisStatusEl.textContent = data.redis === "connected" ? "Online" : "Offline";
    } catch {
        redisStatusEl.textContent = "Offline";
    }
}

async function loadHistory() {
    try {
        const res = await fetch(`${API_BASE}/api/history/${currentUserId}`);
        const data = await res.json();
        chatMessages.innerHTML = "";
        data.messages.forEach(msg => appendMessage(msg.role, msg.content, false));
        msgCountEl.textContent = data.count;
    } catch (e) {
        console.error("History load error:", e);
    }
}

function appendMessage(role, content, isStreaming = false) {
    const msgDiv = document.createElement("div");
    msgDiv.className = `message ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = role === "user" ? "U" : "A";

    const contentDiv = document.createElement("div");
    contentDiv.className = "message-content";
    contentDiv.textContent = content;

    if (isStreaming) {
        const cursor = document.createElement("span");
        cursor.className = "typing-indicator";
        cursor.textContent = "▌";
        contentDiv.appendChild(cursor);
        msgDiv._cursor = cursor;
    }

    msgDiv.appendChild(avatar);
    msgDiv.appendChild(contentDiv);
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return msgDiv;
}

function updateStreamingMessage(msgDiv, token) {
    if (msgDiv._cursor) {
        msgDiv._cursor.remove();
        msgDiv._cursor = null;
    }
    const contentDiv = msgDiv.querySelector(".message-content");
    contentDiv.textContent += token;
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function sendMessage() {
    const message = userInput.value.trim();
    if (!message || isStreaming) return;

    userInput.value = "";
    isStreaming = true;
    sendBtn.disabled = true;

    appendMessage("user", message);
    const assistantMsg = appendMessage("assistant", "", true);

    try {
        const response = await fetch(`${API_BASE}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message, user_id: currentUserId }),
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let fullContent = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.startsWith("data: ")) continue;
                const data = JSON.parse(line.slice(6));

                if (data.type === "token") {
                    fullContent += data.content;
                    updateStreamingMessage(assistantMsg, data.content);
                } else if (data.type === "tool_start") {
                    console.log(`Tool started: ${data.name}`);
                } else if (data.type === "tool_result") {
                    console.log(`Tool result: ${data.name}`);
                } else if (data.type === "done") {
                    fullContent = data.content;
                }
            }
        }

        if (assistantMsg._cursor) {
            assistantMsg._cursor.remove();
        }
        msgCountEl.textContent = parseInt(msgCountEl.textContent) + 2;
    } catch (e) {
        console.error("Send error:", e);
        if (assistantMsg._cursor) {
            assistantMsg._cursor.remove();
        }
        assistantMsg.querySelector(".message-content").textContent = "Xatolik yuz berdi. Qaytadan urinib ko'ring.";
    } finally {
        isStreaming = false;
        sendBtn.disabled = false;
        userInput.focus();
    }
}

async function clearHistory() {
    if (!confirm("Suhbat tarixini tozalamoqchimisiz?")) return;

    try {
        await fetch(`${API_BASE}/api/history/${currentUserId}`, { method: "DELETE" });
        chatMessages.innerHTML = "";
        msgCountEl.textContent = "0";
    } catch (e) {
        console.error("Clear error:", e);
    }
}

sendBtn.addEventListener("click", sendMessage);
userInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter") sendMessage();
});
clearBtn.addEventListener("click", clearHistory);

checkHealth();
loadHistory();
