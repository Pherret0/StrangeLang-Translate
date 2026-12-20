import React, { useEffect, useState } from "react";
import type { KaikkiBuildJob, OfflineDictionaryStatus } from "../types/translator";
import {
  isTauriRuntime,
  openExternalUrl,
  pickOpenFile,
  pickSaveFile
} from "../utils/nativeDialog";

export interface OfflineDictionaryModalProps {
  open: boolean;
  onClose: () => void;
  status: OfflineDictionaryStatus | null;
  onMount: (path: string) => Promise<OfflineDictionaryStatus>;
  onUnmount: () => Promise<OfflineDictionaryStatus>;
  onStartBuild: (inputPath: string, outputPath?: string) => Promise<KaikkiBuildJob>;
  onPollBuild: (jobId: string) => Promise<KaikkiBuildJob>;
  onStatusChanged: (nextStatus: OfflineDictionaryStatus) => void;
}

export const OfflineDictionaryModal: React.FC<OfflineDictionaryModalProps> = ({
  open,
  onClose,
  status,
  onMount,
  onUnmount,
  onStartBuild,
  onPollBuild,
  onStatusChanged
}) => {
  const [mountPath, setMountPath] = useState(status?.path ?? "");
  const [dumpPath, setDumpPath] = useState("");
  const [outPath, setOutPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [buildJob, setBuildJob] = useState<KaikkiBuildJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [copiedDumpUrl, setCopiedDumpUrl] = useState(false);

  useEffect(() => {
    if (!open) return;
    setMountPath(status?.path ?? "");
    setError(null);
  }, [open, status]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, busy, onClose]);

  useEffect(() => {
    if (
      !open ||
      !buildJob ||
      (buildJob.status !== "queued" && buildJob.status !== "running")
    ) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const snap = await onPollBuild(buildJob.job_id);
        setBuildJob(snap);
        if (snap.status === "completed") {
          setNotice(snap.message || "Offline dictionary index built and mounted.");
          const mounted = await onMount(snap.output_path);
          onStatusChanged(mounted);
        } else if (snap.status === "failed") {
          setError(snap.error || "Failed to build offline Kaikki SQLite index.");
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to check dictionary build status.");
      }
    }, 800);
    return () => window.clearInterval(timer);
  }, [open, buildJob, onPollBuild, onMount, onStatusChanged]);

  if (!open) return null;

  const isBuilding =
    buildJob !== null && (buildJob.status === "queued" || buildJob.status === "running");

  const handleMount = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!mountPath.trim()) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const next = await onMount(mountPath.trim());
      onStatusChanged(next);
      setNotice("Offline Kaikki SQLite index mounted.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to mount SQLite index.");
    } finally {
      setBusy(false);
    }
  };

  const handleUnmount = async () => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const next = await onUnmount();
      onStatusChanged(next);
      setNotice("Offline dictionary unmounted.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to unmount offline dictionary.");
    } finally {
      setBusy(false);
    }
  };

  const handleBuild = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dumpPath.trim()) return;
    setError(null);
    setNotice(null);
    try {
      const job = await onStartBuild(dumpPath.trim(), outPath.trim() || undefined);
      setBuildJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start Kaikki SQLite build.");
    }
  };

  return (
    <div
      className="sl-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Offline Pronunciation Dictionary"
      onClick={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <div className="sl-modal" style={{ maxWidth: 620 }}>
        <div className="sl-modal-header">
          <h3 style={{ margin: 0, fontSize: "1rem" }}>Offline Kaikki Dictionary Index</h3>
          <button type="button" className="sl-btn" onClick={onClose} disabled={busy}>
            Close
          </button>
        </div>

        <div className="sl-modal-body" style={{ gap: "0.8rem" }}>
          <p style={{ fontSize: "0.84rem", color: "var(--text-muted)", margin: 0 }}>
            Mount a compacted <span className="st-code">kaikki_en.sqlite</span> index for fast,
            completely offline English pronunciation lookup without hitting live Kaikki/Wiktionary.
          </p>

          {error && <div className="sl-banner sl-banner-error">{error}</div>}
          {notice && <div className="sl-banner">{notice}</div>}

          <div
            className="sl-card"
            style={{ padding: "0.65rem 0.85rem", fontSize: "0.84rem" }}
          >
            <strong>Status: </strong>
            {status?.mounted ? (
              <span>
                Mounted ({status.entry_count !== null ? `${status.entry_count.toLocaleString()} entries` : "ready"})
                {status.path && (
                  <div className="st-code" style={{ fontSize: "0.76rem", marginTop: "0.2rem", wordBreak: "break-all" }}>
                    {status.path}
                  </div>
                )}
              </span>
            ) : (
              <span>Not mounted (using pre-baked permissive dictionaries and optional live lookup)</span>
            )}
          </div>

          <form onSubmit={handleMount}>
            <label style={{ display: "block", fontSize: "0.82rem", fontWeight: 600, marginBottom: "0.25rem" }}>
              Mount Existing SQLite Index (.sqlite)
            </label>
            <div className="sl-row" style={{ gap: "0.45rem" }}>
              <input
                type="text"
                className="sl-input"
                style={{ flex: 1 }}
                value={mountPath}
                onChange={(e) => setMountPath(e.target.value)}
                placeholder="C:\path\to\kaikki_en.sqlite"
              />
              {isTauriRuntime() && (
                <button
                  type="button"
                  className="sl-btn"
                  onClick={async () => {
                    const chosen = await pickOpenFile({
                      title: "Select Offline Kaikki SQLite Index",
                      filters: [{ name: "SQLite Database", extensions: ["sqlite", "db"] }]
                    });
                    if (chosen) setMountPath(chosen);
                  }}
                >
                  Browse…
                </button>
              )}
              <button type="submit" className="sl-btn sl-btn-primary" disabled={busy || !mountPath.trim()}>
                Mount
              </button>
              {status?.mounted && (
                <button type="button" className="sl-btn" disabled={busy} onClick={() => void handleUnmount()}>
                  Unmount
                </button>
              )}
            </div>
          </form>

          <form
            onSubmit={handleBuild}
            style={{ borderTop: "1px solid var(--border)", paddingTop: "0.8rem" }}
          >
            <label style={{ display: "block", fontSize: "0.82rem", fontWeight: 600, marginBottom: "0.35rem" }}>
              Build Index from Kaikki Dump (.jsonl or .jsonl.gz)
            </label>
            <div
              className="sl-card"
              style={{
                padding: "0.55rem 0.75rem",
                marginBottom: "0.6rem",
                fontSize: "0.78rem",
                color: "var(--text-muted)",
                lineHeight: 1.45
              }}
            >
              Download <span className="st-code">raw-wiktextract-data.jsonl.gz</span> (~2.9 GB) from{" "}
              <a
                href="https://kaikki.org/dictionary/rawdata.html"
                target="_blank"
                rel="noopener noreferrer"
                className="st-code"
                style={{
                  color: "var(--accent)",
                  textDecoration: "underline",
                  userSelect: "text",
                  wordBreak: "break-all"
                }}
                onClick={(e) => {
                  if (isTauriRuntime()) {
                    e.preventDefault();
                    openExternalUrl("https://kaikki.org/dictionary/rawdata.html");
                  }
                }}
              >
                https://kaikki.org/dictionary/rawdata.html
              </a>{" "}
              <button
                type="button"
                className="sl-btn"
                style={{
                  padding: "0.08rem 0.45rem",
                  fontSize: "0.74rem",
                  verticalAlign: "baseline"
                }}
                onClick={() => {
                  void navigator.clipboard
                    ?.writeText("https://kaikki.org/dictionary/rawdata.html")
                    .then(() => {
                      setCopiedDumpUrl(true);
                      window.setTimeout(() => setCopiedDumpUrl(false), 1800);
                    })
                    .catch(() => undefined);
                }}
              >
                {copiedDumpUrl ? "Copied" : "Copy URL"}
              </button>
              . Keep the <span className="st-code">.jsonl.gz</span> file compressed (the builder
              streams it directly in constant memory); the finished{" "}
              <span className="st-code">kaikki_en.sqlite</span> index is typically 30–80 MB, after
              which you can delete the dump. Applies only to{" "}
              <span className="st-code">allow_sharealike</span> packs/projects (CC BY-SA 4.0).
            </div>
            <div className="sl-row" style={{ gap: "0.45rem", marginBottom: "0.5rem" }}>
              <input
                type="text"
                className="sl-input"
                style={{ flex: 1 }}
                value={dumpPath}
                onChange={(e) => setDumpPath(e.target.value)}
                placeholder="C:\path\to\kaikki.org-dictionary-English.jsonl.gz"
              />
              {isTauriRuntime() && (
                <button
                  type="button"
                  className="sl-btn"
                  onClick={async () => {
                    const chosen = await pickOpenFile({
                      title: "Select Kaikki JSONL Dump",
                      filters: [{ name: "Kaikki JSONL Dump", extensions: ["jsonl", "gz"] }]
                    });
                    if (chosen) setDumpPath(chosen);
                  }}
                >
                  Browse…
                </button>
              )}
            </div>

            <label style={{ display: "block", fontSize: "0.78rem", color: "var(--text-muted)", marginBottom: "0.25rem" }}>
              Output SQLite Path (leave blank to store in StrangeLang AppData)
            </label>
            <div className="sl-row" style={{ gap: "0.45rem" }}>
              <input
                type="text"
                className="sl-input"
                style={{ flex: 1 }}
                value={outPath}
                onChange={(e) => setOutPath(e.target.value)}
                placeholder="Optional output path (kaikki_en.sqlite)"
              />
              {isTauriRuntime() && (
                <button
                  type="button"
                  className="sl-btn"
                  onClick={async () => {
                    const chosen = await pickSaveFile({
                      title: "Choose Output SQLite Path",
                      defaultPath: "kaikki_en.sqlite",
                      filters: [{ name: "SQLite Database", extensions: ["sqlite"] }]
                    });
                    if (chosen) setOutPath(chosen);
                  }}
                >
                  Browse…
                </button>
              )}
              <button
                type="submit"
                className="sl-btn sl-btn-primary"
                disabled={isBuilding || !dumpPath.trim()}
              >
                {isBuilding ? "Building…" : "Build Index"}
              </button>
            </div>

            {buildJob && (
              <div className="sl-card" style={{ padding: "0.6rem 0.75rem", marginTop: "0.65rem" }}>
                <div className="sl-row" style={{ justifyContent: "space-between", fontSize: "0.8rem" }}>
                  <strong>Status: {buildJob.status}</strong>
                  <span>
                    {buildJob.rows_scanned.toLocaleString()} scanned /{" "}
                    {buildJob.entries_written.toLocaleString()} indexed
                  </span>
                </div>
                <div className="sl-progress-track" style={{ marginTop: "0.35rem" }}>
                  {isBuilding ? (
                    <div className="sl-progress-bar-indeterminate" />
                  ) : (
                    <div
                      className="sl-progress-bar"
                      style={{ width: buildJob.status === "completed" ? "100%" : "0%" }}
                    />
                  )}
                </div>
                {buildJob.message && (
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: "0.3rem" }}>
                    {buildJob.message}
                  </div>
                )}
              </div>
            )}
          </form>
        </div>
      </div>
    </div>
  );
};
