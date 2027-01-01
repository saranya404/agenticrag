import { useState } from "react";
import UserDashboard from "./components/UserDashboard";
import TestingDashboard from "./components/TestingDashboard";

export default function App() {
  const [view, setView] = useState("user");

  const tabClass = (name) =>
    `rounded-md px-4 py-2 text-sm font-medium ${
      view === name ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-200"
    }`;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <h1 className="text-lg font-semibold">Document Assistant</h1>
          <nav className="flex gap-2">
            <button className={tabClass("user")} onClick={() => setView("user")}>Assistant</button>
            {/* <button className={tabClass("testing")} onClick={() => setView("testing")}>Testing</button> */}
          </nav>
        </div>
      </header>

      {/* Both views stay mounted so a paused conversation isn't lost when you switch tabs */}
      <main className="mx-auto max-w-6xl px-4 py-6">
        <div className={view === "user" ? "" : "hidden"}><UserDashboard /></div>
        <div className={view === "testing" ? "" : "hidden"}><TestingDashboard /></div>
      </main>
    </div>
  );
}