const engineSelect = document.querySelector("#engine");
const storeSelect = document.querySelector("#store");
const topKInput = document.querySelector("#top-k");
const pdfInput = document.querySelector("#pdf");
const questionInput = document.querySelector("#question");
const sendButton = document.querySelector("#send");
const chatForm = document.querySelector("#chat-form");
const messagesElement = document.querySelector("#messages");
const welcomeElement = document.querySelector("#welcome");
const toastElement = document.querySelector("#toast");

let toastTimer;

const themeToggle = document.querySelector("#theme-toggle");

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("rag-theme", theme);
  const dark = theme === "dark";
  themeToggle.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  themeToggle.title = dark ? "Switch to light theme" : "Switch to dark theme";
  themeToggle.innerHTML = dark
    ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.66 6.34l1.41-1.41"/></svg>'
    : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z"/></svg>';
  document.querySelector('meta[name="theme-color"]').setAttribute("content", dark ? "#07101d" : "#edf3fa");
}

applyTheme(document.documentElement.dataset.theme || "dark");
themeToggle.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});

function showToast(message) {
  toastElement.textContent = message;
  toastElement.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastElement.classList.remove("visible"), 2400);
}

function removeWelcome() {
  if (welcomeElement?.isConnected) {
    welcomeElement.remove();
  }
}

function scrollMessages() {
  messagesElement.scrollTop = messagesElement.scrollHeight;
}

function addMessage(role, text) {
  removeWelcome();
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrapper.appendChild(bubble);
  messagesElement.appendChild(wrapper);
  scrollMessages();
  return wrapper;
}

function addSources(sources) {
  if (!sources?.length) return;
  const panel = document.createElement("div");
  panel.className = "sources visible";

  const heading = document.createElement("strong");
  heading.textContent = "Sources";
  panel.appendChild(heading);

  sources.forEach((source, index) => {
    const item = document.createElement("div");
    item.className = "sources-item";
    item.textContent = `[${index + 1}] ${source.record} · ${source.source}`;
    panel.appendChild(item);
  });
  messagesElement.appendChild(panel);
  scrollMessages();
}

async function refreshStatus() {
  const response = await fetch("/api/status", { cache: "no-store" });
  if (!response.ok) throw new Error("Could not load status");
  const status = await response.json();
  document.querySelector("#status-engine").textContent =
    status.engine === "offline" ? "Offline mode" : status.engine;
  document.querySelector("#status-detail").textContent =
    `${status.store} store · ${status.documents} indexed chunks`;
  document.querySelector("#chat-meta").textContent =
    `${status.store} · ${status.documents} indexed chunks`;
  pdfInput.checked = Boolean(status.pdf_enabled);
  storeSelect.value = status.store;
  await refreshDocuments();
}

async function refreshDocuments() {
  const response = await fetch("/api/docs", { cache: "no-store" });
  if (!response.ok) return;
  const data = await response.json();
  const container = document.querySelector("#documents");
  container.replaceChildren();
  if (!data.documents.length) {
    const empty = document.createElement("div");
    empty.className = "document";
    empty.textContent = "No documents";
    container.appendChild(empty);
    return;
  }
  data.documents.forEach((name) => {
    const item = document.createElement("div");
    item.className = "document";
    const icon = document.createElement("span");
    icon.className = "document-icon";
    const label = document.createElement("span");
    label.className = "document-name";
    label.textContent = name;
    label.title = name;
    if (name.toLowerCase().endsWith(".pdf")) {
      const viewLink = document.createElement("a");
      viewLink.className = "document-view";
      viewLink.href = `/api/pdf-view/${encodeURIComponent(name)}`;
      viewLink.target = "_blank";
      viewLink.rel = "noopener noreferrer";
      viewLink.textContent = "View";
      viewLink.title = `View original PDF: ${name}`;
      viewLink.setAttribute("aria-label", `View original PDF: ${name}`);
      item.append(icon, label, viewLink);
    } else {
      item.append(icon, label);
    }
    const deleteButton = document.createElement("button");
    deleteButton.className = "document-delete";
    deleteButton.type = "button";
    deleteButton.textContent = "×";
    deleteButton.title = `Delete ${name}`;
    deleteButton.setAttribute("aria-label", `Delete ${name}`);
    deleteButton.addEventListener("click", async () => {
      if (!window.confirm(`Delete "${name}"?`)) return;
      try {
        const deleteResponse = await fetch(`/api/docs/${encodeURIComponent(name)}`, {
          method: "DELETE"
        });
        const result = await deleteResponse.json();
        if (!deleteResponse.ok) throw new Error(result.detail || "Could not delete document");
        await refreshStatus();
        showToast(`${name} deleted.`);
      } catch (error) {
        showToast(error.message);
      }
    });
    item.append(deleteButton);
    container.appendChild(item);
  });
}

async function sendQuestion() {
  const question = questionInput.value.trim();
  if (!question) return;

  const top_k = Number(topKInput.value);
  if (!Number.isInteger(top_k) || top_k < 1 || top_k > 20) {
    showToast("Source chunks must be between 1 and 20.");
    return;
  }

  addMessage("user", question);
  questionInput.value = "";
  questionInput.style.height = "44px";
  sendButton.disabled = true;
  const thinking = addMessage("assistant", "Searching the knowledge base...");

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k })
    });
    const result = await response.json();
    thinking.querySelector(".bubble").textContent =
      response.ok ? result.answer : (result.detail || "Request failed");
    if (response.ok) addSources(result.sources);
  } catch (error) {
    thinking.querySelector(".bubble").textContent =
      "Unable to reach the RAG service.";
  } finally {
    sendButton.disabled = !questionInput.value.trim();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendQuestion();
});

questionInput.addEventListener("input", () => {
  questionInput.style.height = "44px";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 140)}px`;
  sendButton.disabled = !questionInput.value.trim();
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!sendButton.disabled) sendQuestion();
  }
});

document.querySelector("#new-chat").addEventListener("click", () => {
  messagesElement.replaceChildren();
  const welcome = welcomeElement.cloneNode(true);
  welcomeElement.removeAttribute("id");
  messagesElement.appendChild(welcome);
  questionInput.value = "";
  sendButton.disabled = true;
});

document.querySelector("#reindex").addEventListener("click", async () => {
  const button = document.querySelector("#reindex");
  button.disabled = true;
  button.textContent = "Rebuilding...";
  try {
    const response = await fetch("/api/reindex", { method: "POST" });
    if (!response.ok) throw new Error();
    await refreshStatus();
    showToast("Knowledge index rebuilt.");
  } catch (error) {
    showToast("Could not rebuild the index.");
  } finally {
    button.disabled = false;
    button.textContent = "Rebuild knowledge index";
  }
});

engineSelect.addEventListener("change", async () => {
  try {
    const response = await fetch("/api/engine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ engine: engineSelect.value })
    });
    if (!response.ok) throw new Error();
    await refreshStatus();
    showToast("Engine updated.");
  } catch (error) {
    showToast("Could not update the engine.");
  }
});

storeSelect.addEventListener("change", async () => {
  try {
    const response = await fetch("/api/store", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ store: storeSelect.value })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Could not update vector store");
    await refreshStatus();
    showToast("Vector store updated.");
  } catch (error) {
    showToast(error.message);
  }
});

pdfInput.addEventListener("change", async () => {
  try {
    const response = await fetch(`/api/pdf?enabled=${pdfInput.checked}`, { method: "POST" });
    if (!response.ok) throw new Error();
    await refreshStatus();
    showToast(pdfInput.checked ? "PDF indexing enabled." : "PDF indexing disabled.");
  } catch (error) {
    showToast("Could not update PDF settings.");
  }
});

document.querySelector("#document-upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  try {
    const response = await fetch("/api/docs", { method: "POST", body: formData });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Upload failed");
    await refreshStatus();
    showToast(`${file.name} uploaded.`);
  } catch (error) {
    showToast(error.message);
  } finally {
    event.target.value = "";
  }
});

refreshStatus().catch(() => showToast("Could not connect to the RAG service."));
