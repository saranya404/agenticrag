const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function request(path, options) {
  const response = await fetch(`${BASE_URL}${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : null;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return data;
}

function post(path, body) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const listDocuments = () => request("/documents");

export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/documents/upload", { method: "POST", body: form });
}

export const sendQuestion = (question, threadId, documentNames) =>
  post("/chat", { question, thread_id: threadId, document_names: documentNames });

export const resumeChat = (threadId, response) =>
  post("/chat/resume", { thread_id: threadId, response });

export const startEvaluation = (limit) =>
  request(`/evaluation/run${limit ? `?limit=${limit}` : ""}`, { method: "POST" });

export const getEvaluationStatus = () => request("/evaluation/status");
export const getLatestEvaluation = () => request("/evaluation/latest");