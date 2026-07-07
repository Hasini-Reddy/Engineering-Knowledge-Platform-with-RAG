const form = document.getElementById("ask-form");
const uploadForm = document.getElementById("upload-form");
const pdfInput = document.getElementById("pdf-file");
const uploadButton = document.getElementById("upload-button");
const uploadStatus = document.getElementById("upload-status");
const questionInput = document.getElementById("question");
const topKInput = document.getElementById("top-k");
const submitButton = document.getElementById("submit-button");
const answerState = document.getElementById("answer-state");
const answerContent = document.getElementById("answer-content");
const answerText = document.getElementById("answer-text");
const citationsList = document.getElementById("citations-list");
const evidenceList = document.getElementById("evidence-list");
const healthStatus = document.getElementById("health-status");
const corpusSummary = document.getElementById("corpus-summary");
const suggestionButtons = document.querySelectorAll(".suggestion-chip");

async function loadStatus() {
  try {
    const [healthResponse, corpusResponse] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/corpus"),
    ]);

    const health = await healthResponse.json();
    const corpus = await corpusResponse.json();

    healthStatus.textContent = "Ready";
    corpusSummary.textContent = `${corpus.sources.length} source files indexed across ${corpus.chunks} chunks.`;
  } catch (error) {
    healthStatus.textContent = "Offline";
    corpusSummary.textContent = "Unable to reach the local backend. Start the server with `python app.py serve`.";
  }
}

function setUploadStatus(message, isError = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error-state", isError);
}

function renderCitations(citations) {
  citationsList.innerHTML = "";
  citations.forEach((citation) => {
    const item = document.createElement("li");
    item.className = "citation-item";
    item.innerHTML = `
      <strong>${citation.source}</strong>
      <span class="meta-line">${citation.chunk_id} | score ${citation.score}</span>
    `;
    citationsList.appendChild(item);
  });
}

function renderEvidence(chunks) {
  evidenceList.innerHTML = "";
  chunks.forEach((chunk) => {
    const item = document.createElement("article");
    item.className = "evidence-item";
    item.innerHTML = `
      <strong>${chunk.source}</strong>
      <span class="meta-line">${chunk.chunk_id} | similarity ${chunk.score.toFixed(4)}</span>
      <p>${chunk.text}</p>
    `;
    evidenceList.appendChild(item);
  });
}

function showIdle(message) {
  answerState.textContent = message;
  answerState.classList.remove("hidden");
  answerContent.classList.add("hidden");
}

async function submitQuestion(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    showIdle("Enter a question to run retrieval.");
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = "Running...";
  showIdle("Retrieving relevant passages and drafting a grounded answer...");
  evidenceList.innerHTML = '<div class="empty-state">Matching evidence is loading.</div>';

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        top_k: Number(topKInput.value),
      }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "The request failed.");
    }

    answerText.textContent = payload.answer;
    renderCitations(payload.citations);
    renderEvidence(payload.retrieved_chunks);

    answerState.classList.add("hidden");
    answerContent.classList.remove("hidden");
  } catch (error) {
    showIdle(error.message || "Something went wrong while querying the backend.");
    evidenceList.innerHTML = '<div class="empty-state">No evidence to show because the request did not complete.</div>';
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Run retrieval";
  }
}

async function uploadPdf(event) {
  event.preventDefault();
  const file = pdfInput.files[0];
  if (!file) {
    setUploadStatus("Choose a PDF file before uploading.", true);
    return;
  }

  uploadButton.disabled = true;
  uploadButton.textContent = "Uploading...";
  setUploadStatus("Uploading PDF, extracting text, and rebuilding the corpus...");

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/api/upload-pdf", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "The PDF upload failed.");
    }

    setUploadStatus(
      `${payload.message} Added ${payload.text_file} and rebuilt the corpus to ${payload.chunks} chunks.`
    );
    uploadForm.reset();
    await loadStatus();
  } catch (error) {
    setUploadStatus(error.message || "Something went wrong while uploading the PDF.", true);
  } finally {
    uploadButton.disabled = false;
    uploadButton.textContent = "Upload and index PDF";
  }
}

suggestionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question;
    questionInput.focus();
  });
});

form.addEventListener("submit", submitQuestion);
uploadForm.addEventListener("submit", uploadPdf);
loadStatus();
