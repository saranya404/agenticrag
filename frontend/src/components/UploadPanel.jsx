import { useState } from "react";
import { uploadDocument } from "../api";

export default function UploadPanel({ documents, selected, onToggle, onUploaded }) {
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState("");

  async function handleFile(event) {
    const file = event.target.files[0];
    if (!file) return;
    setUploading(true);
    setMessage("");
    try {
      const result = await uploadDocument(file);
      setMessage(`Uploaded ${result.document_name} (${result.chunks_stored} chunks).`);
      onUploaded();
    } catch (error) {
      setMessage(`Upload failed: ${error.message}`);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  return (
    <section className="rounded-lg border bg-white p-4">
      <h2 className="font-semibold">Documents</h2>

      <label className="mt-3 block text-sm text-slate-600">
        Upload a PDF
        <input
          type="file"
          accept=".pdf,application/pdf"
          onChange={handleFile}
          disabled={uploading}
          className="mt-1 block w-full text-sm"
        />
      </label>
      {uploading && <p className="mt-2 text-sm text-slate-500">Processing, this can take a moment...</p>}
      {message && <p className="mt-2 text-sm text-slate-700">{message}</p>}

      <h3 className="mt-5 text-sm font-medium">Search in</h3>
      <p className="text-xs text-slate-500">Select documents to limit the search. None selected means all.</p>
      <ul className="mt-2 space-y-1">
        {documents.length === 0 && <li className="text-sm text-slate-400">No documents yet.</li>}
        {documents.map((name) => (
          <li key={name}>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={selected.includes(name)} onChange={() => onToggle(name)} />
              {name}
            </label>
          </li>
        ))}
      </ul>
    </section>
  );
}