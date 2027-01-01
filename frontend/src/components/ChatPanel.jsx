import { useEffect, useRef, useState } from "react";
import { resumeChat, sendQuestion } from "../api";

const STORAGE_KEY = "chat-history";

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
  } catch {
    return [];
  }
}

// threadid generation

const THREAD_KEY = "chat-thread-id";

function loadThreadId() {
  let id = localStorage.getItem(THREAD_KEY);
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem(THREAD_KEY, id);
  }
  return id;
}

function Citations({ citations }) {
  if (!citations || citations.length === 0) return null;
  return (
    <div className="mt-3 border-t pt-2 text-xs text-slate-600">
      <p className="font-medium">Sources</p>
      <ul className="mt-1 space-y-1">
        {citations.map((c) => (
          <li key={`${c.document_name}-${c.page_number}`}>
            <details>
              <summary className="cursor-pointer">
                {c.numbers ? `[${c.numbers.join("][")}] ` : ""}
                {c.document_name}, page {c.page_number}
              </summary>
              <p className="mt-1 rounded bg-slate-50 p-2 text-slate-500">{c.snippet}...</p>
            </details>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Message({ message }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] rounded-lg bg-slate-900 px-3 py-2 text-sm text-white">{message.text}</div>
      </div>
    );
  }
  const isError = message.kind === "error";
  const isClarification = message.kind === "clarification";
  return (
    <div className="flex justify-start">
      <div className={`max-w-[85%] rounded-lg border px-3 py-2 text-sm ${isError ? "border-red-300 bg-red-50 text-red-800" : "bg-white"}`}>
        {isClarification && (
          <p className="mb-1 text-xs font-semibold uppercase text-amber-700">I need a clarification</p>
        )}
        <p className="whitespace-pre-wrap">{message.text}</p>
        <Citations citations={message.citations} />
      </div>
    </div>
  );
}

export default function ChatPanel({ selectedDocuments }) {
  const [messages, setMessages] = useState(loadHistory);
  const [input, setInput] = useState("");
  const [pending, setPending] = useState(null); // { threadId } while the agent waits for our reply
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  const [threadId, setThreadId] = useState(loadThreadId);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const addMessage = (message) => setMessages((previous) => [...previous, message]);

  function showResult(result) {
    if (result.status === "needs_input") {
      setPending({ threadId: result.thread_id });
      addMessage({ role: "assistant", kind: "clarification", text: result.request.message });
    } else {
      setPending(null);
      addMessage({ role: "assistant", kind: "answer", text: result.answer, citations: result.citations });
    }
  }

  async function submit(text) {
    if (!text.trim() || loading) return;
    addMessage({ role: "user", text });
    setInput("");
    setLoading(true);
    try {
      const documents = selectedDocuments.length > 0 ? selectedDocuments : null;
      const result = pending
        ? await resumeChat(pending.threadId, text)
        : await sendQuestion(text, threadId, documents);
      showResult(result);
    } catch (error) {
      setPending(null);
      addMessage({ role: "assistant", kind: "error", text: error.message });
    } finally {
      setLoading(false);
    }
  }

  function clearHistory() {
    const newId = crypto.randomUUID();
    setThreadId(newId);
    setMessages([]);
    setPending(null);
  }

  return (
    <section className="flex h-[70vh] flex-col rounded-lg border bg-white">
      <div className="flex items-center justify-between border-b px-4 py-2">
        <h2 className="font-semibold">Ask your documents</h2>
        <button onClick={clearHistory} className="text-xs text-slate-500 hover:underline">Clear history</button>
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto bg-slate-50 p-4">
        {messages.length === 0 && (
          <p className="text-sm text-slate-400">Upload a PDF on the left, then ask a question.</p>
        )}
        {messages.map((message, index) => (
          <Message key={index} message={message} />
        ))}
        {loading && <p className="text-sm text-slate-500">Thinking...</p>}
        <div ref={bottomRef} />
      </div>

      <div className="border-t p-3">
        {pending && (
          <p className="mb-2 text-xs text-amber-700">The assistant is waiting for your reply.</p>
        )}
        <form onSubmit={(event) => { event.preventDefault(); submit(input); }} className="flex gap-2">
          <input
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder={pending ? "Type your reply..." : "Ask a question about your documents..."}
            className="flex-1 rounded-md border px-3 py-2 text-sm"
          />
          <button type="submit" disabled={loading || !input.trim()}
            className="rounded-md bg-slate-900 px-4 py-2 text-sm text-white disabled:opacity-50">
            {pending ? "Reply" : "Ask"}
          </button>
        </form>
      </div>
    </section>
  );
}