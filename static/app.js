const state = {
  selectedFiles: [],
  history: [],
  selectedDocumentId: null,
  conversationId: localStorage.getItem("rag-conversation-id") || null,
};

const dropzone = document.getElementById("dropzone");
const pdfInput = document.getElementById("pdf-file");
const selectedFilesPanel = document.getElementById("selected-files-panel");
const selectedFilesCount = document.getElementById("selected-files-count");
const selectedFilesList = document.getElementById("selected-files-list");
const clearSelectedFilesButton = document.getElementById("clear-selected-files");
const uploadButton = document.getElementById("upload-button");
const uploadStatus = document.getElementById("upload-status");
const uploadProgress = document.getElementById("upload-progress");
const uploadProgressBar = document.getElementById("upload-progress-bar");
const askForm = document.getElementById("ask-form");
const askButton = document.getElementById("ask-button");
const questionInput = document.getElementById("question");
const topKInput = document.getElementById("top-k");
const legacyToggle = document.getElementById("legacy-toggle");
const streamToggle = document.getElementById("stream-toggle");
const answerState = document.getElementById("answer-state");
const answerContent = document.getElementById("answer-content");
const answerText = document.getElementById("answer-text");
const citationsList = document.getElementById("citations-list");
const evidenceList = document.getElementById("evidence-list");
const historyList = document.getElementById("history-list");
const documentsList = document.getElementById("documents-list");
const documentViewer = document.getElementById("document-viewer");
const themeToggle = document.getElementById("theme-toggle");
const clearConversationButton = document.getElementById("clear-conversation");

const metricDocuments = document.getElementById("metric-documents");
const metricChunks = document.getElementById("metric-chunks");
const metricDimension = document.getElementById("metric-dimension");
const metricVectorDb = document.getElementById("metric-vector-db");
const metricRetrievalLatency = document.getElementById("metric-retrieval-latency");
const metricModel = document.getElementById("metric-model");

const suggestionButtons = document.querySelectorAll(".suggestion-chip");

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("rag-theme", theme);
}

function toggleTheme() {
  const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  setTheme(current === "dark" ? "light" : "dark");
}

function initializeTheme() {
  setTheme(localStorage.getItem("rag-theme") || "light");
}

function setStatus(message, isError = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error-state", isError);
}

function setAnswerIdle(message) {
  answerState.textContent = message;
  answerState.classList.remove("hidden");
  answerContent.classList.add("hidden");
}

function formatScore(score) {
  return Number(score).toFixed(4);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes ?? 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function renderMetrics(metrics, corpus) {
  metricDocuments.textContent = metrics.indexed_documents ?? corpus.documents ?? "-";
  metricChunks.textContent = metrics.total_chunks ?? corpus.chunks ?? "-";
  metricDimension.textContent = metrics.embedding_dimension ?? "-";
  metricVectorDb.textContent = metrics.vector_database ?? "-";
  metricRetrievalLatency.textContent = `${metrics.average_retrieval_latency_ms ?? 0} ms`;
  const hybridLabel = metrics.hybrid_retrieval ? " | hybrid" : "";
  metricModel.textContent = `${metrics.embedding_model ?? "-"}${hybridLabel}`;
}

function renderCitations(citations) {
  citationsList.innerHTML = "";
  citations.forEach((citation) => {
    const li = document.createElement("li");
    li.className = "citation-item";
    li.innerHTML = `
      <strong>[${citation.citation_number}] ${escapeHtml(citation.source)}</strong>
      <span class="meta-line">chunk ${escapeHtml(citation.chunk_id)} | rerank ${formatScore(citation.reranker_score ?? citation.score)} | fused ${formatScore(citation.score)} | dense ${formatScore(citation.dense_score ?? 0)} | bm25 ${formatScore(citation.bm25_score ?? 0)} | page ${citation.page_number ?? "n/a"}</span>
    `;
    citationsList.appendChild(li);
  });
}

function renderEvidence(chunks) {
  evidenceList.innerHTML = "";
  if (!chunks.length) {
    evidenceList.innerHTML = '<div class="status-message">No chunks were returned for this query.</div>';
    return;
  }
  chunks.forEach((chunk, index) => {
    const card = document.createElement("article");
    card.className = "evidence-item";
    card.innerHTML = `
      <div class="evidence-header">
        <strong>[${index + 1}] ${escapeHtml(chunk.source)}</strong>
        <span class="badge">rerank ${formatScore(chunk.reranker_score ?? chunk.score)}</span>
      </div>
      <span class="meta-line">${escapeHtml(chunk.chunk_id)} | fused ${formatScore(chunk.score)} | dense ${formatScore(chunk.dense_score ?? 0)} | bm25 ${formatScore(chunk.bm25_score ?? 0)} | page ${chunk.page_number ?? "n/a"} | ${escapeHtml(chunk.document_id)}</span>
      <p>${escapeHtml(chunk.text)}</p>
    `;
    evidenceList.appendChild(card);
  });
}

function renderHistory() {
  historyList.innerHTML = "";
  if (!state.history.length) {
    historyList.innerHTML = '<div class="status-message">Your recent questions will appear here.</div>';
    return;
  }
  state.history.forEach((item) => {
    const button = document.createElement("button");
    button.className = "history-item";
    button.type = "button";
    button.innerHTML = `<strong>${item.question}</strong><span>${item.mode}</span>`;
    button.addEventListener("click", () => {
      questionInput.value = item.question;
      answerText.textContent = item.answer;
      renderCitations(item.citations);
      renderEvidence(item.retrieved_chunks);
      answerState.classList.add("hidden");
      answerContent.classList.remove("hidden");
    });
    historyList.appendChild(button);
  });
}

function renderDocuments(documents) {
  documentsList.innerHTML = "";
  if (!documents.length) {
    documentsList.innerHTML = '<div class="status-message">No documents have been indexed yet.</div>';
    return;
  }

  documents.forEach((doc) => {
    const item = document.createElement("div");
    item.className = "document-item";
    const uploadedBadge = doc.is_uploaded ? '<span class="badge badge-accent">uploaded</span>' : '<span class="badge">base</span>';
    item.innerHTML = `
      <div class="document-main">
        <button class="document-open" type="button" title="${escapeHtml(doc.source_filename)}">${escapeHtml(doc.source_filename)}</button>
        <span class="meta-line">${doc.chunk_count} chunks | ${escapeHtml(doc.source_type)}${doc.page_count ? ` | ${doc.page_count} page(s)` : ""}</span>
      </div>
      <div class="document-actions">
        ${uploadedBadge}
        ${doc.is_uploaded ? `<button class="ghost-inline delete-doc" type="button" aria-label="Delete ${escapeHtml(doc.source_filename)}">Delete</button>` : ""}
      </div>
    `;

    item.querySelector(".document-open").addEventListener("click", () => loadDocument(doc.document_id));
    const deleteButton = item.querySelector(".delete-doc");
    if (deleteButton) {
      deleteButton.addEventListener("click", () => deleteDocument(doc.document_id, doc.source_filename));
    }
    documentsList.appendChild(item);
  });
}

function renderDocumentViewer(payload) {
  documentViewer.innerHTML = "";
  payload.chunks.forEach((chunk) => {
    const card = document.createElement("article");
    card.className = "viewer-chunk";
    card.innerHTML = `
      <strong>${escapeHtml(chunk.source_filename)}</strong>
      <span class="meta-line">${escapeHtml(chunk.chunk_id)} | page ${chunk.page_number ?? "n/a"}</span>
      <p>${escapeHtml(chunk.text)}</p>
    `;
    documentViewer.appendChild(card);
  });
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.detail || payload.error || "Request failed.");
  }
  return payload;
}

async function loadDashboard() {
  const [corpus, metrics, docs] = await Promise.all([
    fetchJson("/api/corpus"),
    fetchJson("/api/metrics"),
    fetchJson("/api/documents"),
  ]);

  renderMetrics(metrics, corpus);
  renderDocuments(docs.documents);
}

function renderSelectedFiles() {
  selectedFilesList.innerHTML = "";
  if (!state.selectedFiles.length) {
    selectedFilesPanel.classList.add("hidden");
    return;
  }
  selectedFilesPanel.classList.remove("hidden");
  selectedFilesCount.textContent = `${state.selectedFiles.length} PDF file(s) queued for upload`;
  state.selectedFiles.forEach((file, index) => {
    const li = document.createElement("li");
    li.className = "selected-file-item";
    li.innerHTML = `
      <div class="selected-file-meta">
        <strong>${escapeHtml(file.name)}</strong>
        <span class="meta-line">${formatBytes(file.size)}</span>
      </div>
      <button class="ghost-inline remove-file-btn" type="button" aria-label="Remove ${escapeHtml(file.name)}">Remove</button>
    `;
    li.querySelector(".remove-file-btn").addEventListener("click", () => {
      state.selectedFiles.splice(index, 1);
      renderSelectedFiles();
      if (state.selectedFiles.length) {
        setStatus(`${state.selectedFiles.length} PDF file(s) ready for upload.`);
      } else {
        setStatus("Selection cleared.");
      }
    });
    selectedFilesList.appendChild(li);
  });
}

function selectFiles(files) {
  const incoming = [...files];
  const pdfs = incoming.filter((file) => file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf"));
  const ignoredCount = incoming.length - pdfs.length;

  pdfInput.value = "";

  if (!pdfs.length) {
    setStatus("Choose one or more PDF files before uploading.", true);
    renderSelectedFiles();
    return;
  }

  const existingKeys = new Set(
    state.selectedFiles.map((file) => `${file.name}::${file.size}::${file.lastModified}`)
  );
  let addedCount = 0;
  let duplicateQueueCount = 0;
  pdfs.forEach((file) => {
    const key = `${file.name}::${file.size}::${file.lastModified}`;
    if (existingKeys.has(key)) {
      duplicateQueueCount += 1;
      return;
    }
    existingKeys.add(key);
    state.selectedFiles.push(file);
    addedCount += 1;
  });

  renderSelectedFiles();

  const notes = [`${state.selectedFiles.length} PDF file(s) ready for upload.`];
  if (addedCount && state.selectedFiles.length > addedCount) {
    notes.push(`Added ${addedCount}.`);
  }
  if (duplicateQueueCount) {
    notes.push(`Skipped ${duplicateQueueCount} already-queued file(s).`);
  }
  if (ignoredCount) {
    notes.push(`Ignored ${ignoredCount} non-PDF file(s).`);
  }
  setStatus(notes.join(" "));
}

function clearSelectedFiles() {
  state.selectedFiles = [];
  pdfInput.value = "";
  renderSelectedFiles();
  setStatus("Selection cleared.");
}

function uploadFilesWithProgress(files) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));

    xhr.open("POST", "/api/upload-documents");
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        uploadProgress.classList.remove("hidden");
        uploadProgressBar.style.width = `${Math.round((event.loaded / event.total) * 100)}%`;
      }
    };
    xhr.onload = () => {
      uploadProgress.classList.add("hidden");
      uploadProgressBar.style.width = "0%";
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText));
      } else {
        try {
          const payload = JSON.parse(xhr.responseText);
          reject(new Error(payload.detail || payload.error || "Upload failed."));
        } catch (error) {
          reject(new Error("Upload failed."));
        }
      }
    };
    xhr.onerror = () => {
      uploadProgress.classList.add("hidden");
      uploadProgressBar.style.width = "0%";
      reject(new Error("Upload failed because the backend was unreachable."));
    };
    xhr.send(formData);
  });
}

async function handleUpload() {
  if (!state.selectedFiles.length) {
    setStatus("Choose one or more PDFs before uploading.", true);
    return;
  }
  uploadButton.disabled = true;
  setStatus(`Uploading ${state.selectedFiles.length} PDF(s), extracting text, and rebuilding the index...`);
  try {
    const payload = await uploadFilesWithProgress(state.selectedFiles);
    const uploadedNames = (payload.uploaded || []).map((item) => item.filename);
    const skippedNames = payload.skipped_duplicates || [];
    const parts = [];
    if (uploadedNames.length) {
      parts.push(`Indexed ${uploadedNames.length} PDF(s): ${uploadedNames.join(", ")}.`);
    } else {
      parts.push("No new PDFs were indexed.");
    }
    if (skippedNames.length) {
      parts.push(`Skipped ${skippedNames.length} duplicate(s): ${skippedNames.join(", ")}.`);
    }
    parts.push("Existing documents were preserved.");
    setStatus(parts.join(" "));
    state.selectedFiles = [];
    pdfInput.value = "";
    renderSelectedFiles();
    await loadDashboard();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    uploadButton.disabled = false;
  }
}

function setConversationId(conversationId) {
  state.conversationId = conversationId;
  if (conversationId) {
    localStorage.setItem("rag-conversation-id", conversationId);
  } else {
    localStorage.removeItem("rag-conversation-id");
  }
}

async function handleAsk(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    setAnswerIdle("Enter a question to run retrieval.");
    return;
  }

  askButton.disabled = true;
  askButton.textContent = "Running...";
  setAnswerIdle("Retrieving evidence and generating an answer...");
  evidenceList.innerHTML = '<div class="status-message">Retrieval in progress...</div>';

  try {
    if (!legacyToggle.checked && streamToggle.checked) {
      await handleAskStream(question);
      return;
    }

    const payload = await fetchJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number(topKInput.value),
        use_legacy_tfidf: legacyToggle.checked,
        conversation_id: legacyToggle.checked ? null : state.conversationId,
      }),
    });

    if (payload.conversation_id) {
      setConversationId(payload.conversation_id);
    }
    answerText.textContent = payload.answer;
    renderCitations(payload.citations || []);
    renderEvidence(payload.retrieved_chunks || []);
    answerState.classList.add("hidden");
    answerContent.classList.remove("hidden");

    if (payload.conversation_turns?.length) {
      state.history = payload.conversation_turns.map((turn) => ({
        question: turn.question,
        answer: turn.answer,
        citations: turn.citations || [],
        retrieved_chunks: [],
        mode: payload.mode || (legacyToggle.checked ? "legacy_tfidf" : "hybrid_rag"),
      })).reverse();
    } else {
      state.history.unshift({
        question,
        answer: payload.answer,
        citations: payload.citations || [],
        retrieved_chunks: payload.retrieved_chunks || [],
        mode: payload.mode || (legacyToggle.checked ? "legacy_tfidf" : "hybrid_rag"),
      });
      state.history = state.history.slice(0, 8);
    }
    renderHistory();
  } catch (error) {
    setAnswerIdle(error.message || "The question request failed.");
  } finally {
    askButton.disabled = false;
    askButton.textContent = "Run retrieval";
    await loadDashboard();
  }
}

async function handleAskStream(question) {
  const response = await fetch("/api/ask-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      top_k: Number(topKInput.value),
      use_legacy_tfidf: false,
      conversation_id: state.conversationId,
    }),
  });

  if (!response.ok || !response.body) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || payload.error || "Streaming request failed.");
  }

  answerText.textContent = "";
  answerState.classList.add("hidden");
  answerContent.classList.remove("hidden");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let streamMetadata = null;
  let finalPayload = null;

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });

    let separatorIndex = buffer.indexOf("\n\n");
    while (separatorIndex !== -1) {
      const rawEvent = buffer.slice(0, separatorIndex);
      buffer = buffer.slice(separatorIndex + 2);

      const lines = rawEvent.split("\n");
      let eventType = "";
      let data = "";
      for (const line of lines) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        if (line.startsWith("data:")) data += line.slice(5).trim();
      }

      if (data) {
        const payload = JSON.parse(data);
        if (eventType === "metadata") {
          streamMetadata = payload;
          if (payload.conversation_id) setConversationId(payload.conversation_id);
          renderCitations(payload.citations || []);
          renderEvidence(payload.retrieved_chunks || []);
        } else if (eventType === "delta") {
          answerText.textContent += payload.delta || "";
        } else if (eventType === "done") {
          finalPayload = payload;
        }
      }
      separatorIndex = buffer.indexOf("\n\n");
    }

    if (done) break;
  }

  if (finalPayload) {
    answerText.textContent = finalPayload.answer || answerText.textContent;
    if (finalPayload.conversation_turns?.length) {
      state.history = finalPayload.conversation_turns.map((turn) => ({
        question: turn.question,
        answer: turn.answer,
        citations: turn.citations || [],
        retrieved_chunks: [],
        mode: streamMetadata?.mode || "hybrid_rag",
      })).reverse();
      renderHistory();
    }
  }
}

async function loadDocument(documentId) {
  state.selectedDocumentId = documentId;
  documentViewer.innerHTML = '<div class="status-message">Loading document chunks...</div>';
  try {
    const payload = await fetchJson(`/api/documents/${documentId}`);
    renderDocumentViewer(payload);
  } catch (error) {
    documentViewer.innerHTML = `<div class="status-message error-state">${error.message}</div>`;
  }
}

async function deleteDocument(documentId, filename) {
  const confirmed = window.confirm(`Delete uploaded document "${filename}" from the working set and rebuild the index?`);
  if (!confirmed) return;
  try {
    await fetchJson(`/api/documents/${documentId}`, { method: "DELETE" });
    if (state.selectedDocumentId === documentId) {
      documentViewer.innerHTML = '<div class="status-message">Document deleted. Select another source to inspect.</div>';
    }
    await loadDashboard();
    setStatus(`Deleted ${filename} and rebuilt the index.`);
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function clearConversation() {
  const activeConversationId = state.conversationId;
  state.history = [];
  renderHistory();
  setConversationId(null);
  if (!activeConversationId) {
    setAnswerIdle("Started a fresh conversation.");
    return;
  }
  try {
    await fetchJson(`/api/conversations/${activeConversationId}`, { method: "DELETE" });
    setAnswerIdle("Started a fresh conversation.");
  } catch (error) {
    setAnswerIdle("Started a fresh conversation locally.");
  }
}

let dragDepth = 0;

dropzone.addEventListener("click", () => pdfInput.click());
dropzone.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth += 1;
  dropzone.classList.add("dropzone-active");
});
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dropzone-active");
});
dropzone.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) {
    dropzone.classList.remove("dropzone-active");
  }
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropzone.classList.remove("dropzone-active");
  if (event.dataTransfer?.files?.length) {
    selectFiles(event.dataTransfer.files);
  }
});
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    pdfInput.click();
  }
});

pdfInput.addEventListener("change", (event) => selectFiles(event.target.files));
clearSelectedFilesButton.addEventListener("click", clearSelectedFiles);
uploadButton.addEventListener("click", handleUpload);
askForm.addEventListener("submit", handleAsk);
themeToggle.addEventListener("click", toggleTheme);
clearConversationButton.addEventListener("click", clearConversation);

suggestionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question;
    questionInput.focus();
  });
});

initializeTheme();
renderHistory();
loadDashboard().catch((error) => {
  setStatus(error.message || "Unable to load backend status.", true);
});
