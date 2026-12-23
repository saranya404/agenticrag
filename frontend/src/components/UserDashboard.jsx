import { useEffect, useState } from "react";
import { listDocuments } from "../api";
import UploadPanel from "./UploadPanel";
import ChatPanel from "./ChatPanel";

export default function UserDashboard() {
  const [documents, setDocuments] = useState([]);
  const [selected, setSelected] = useState([]);
  const [error, setError] = useState("");

  async function refreshDocuments() {
    try {
      const data = await listDocuments();
      setDocuments(data.documents);
      setSelected((previous) => previous.filter((name) => data.documents.includes(name)));
      setError("");
    } catch {
      setError("Cannot reach the backend. Is it running on port 8000?");
    }
  }

  useEffect(() => {
    refreshDocuments();
  }, []);

  function toggleDocument(name) {
    setSelected((previous) =>
      previous.includes(name) ? previous.filter((n) => n !== name) : [...previous, name]
    );
  }

  return (
    <div>
      {error && <p className="mb-4 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-800">{error}</p>}
      <div className="grid gap-6 md:grid-cols-3">
        <UploadPanel
          documents={documents}
          selected={selected}
          onToggle={toggleDocument}
          onUploaded={refreshDocuments}
        />
        <div className="md:col-span-2">
          <ChatPanel selectedDocuments={selected} />
        </div>
      </div>
    </div>
  );
}