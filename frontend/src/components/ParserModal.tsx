import React, { useEffect, useState } from "react";
import type { ParserInstallJob, ParserOption } from "../types/translator";

export interface ParserModalProps {
  open: boolean;
  onClose: () => void;
  options: ParserOption[];
  currentModel: string;
  currentBackend: string;
  nvidiaGpuDetected: boolean;
  gpuName?: string | null;
  overlayDir?: string | null;
  readOnly?: boolean;
  dialogLabel?: string;
  immediateSelect?: boolean;
  onSelectModel: (modelId: string, backend?: string) => Promise<void>;
  onStartInstall?: (modelId: string, useCuda: boolean) => Promise<ParserInstallJob>;
  onPollInstall?: (jobId: string) => Promise<ParserInstallJob>;
  onInstalledRefresh?: () => Promise<void>;
}

export const ParserModal: React.FC<ParserModalProps> = ({
  open,
  onClose,
  options,
  currentModel,
  currentBackend,
  nvidiaGpuDetected,
  gpuName,
  overlayDir,
  readOnly = false,
  dialogLabel = "English Grammar Parser",
  immediateSelect = false,
  onSelectModel,
  onStartInstall,
  onPollInstall,
  onInstalledRefresh
}) => {
  const [selected, setSelected] = useState(currentModel);
  const [useCuda, setUseCuda] = useState(false);
  const [busy, setBusy] = useState(false);
  const [installJob, setInstallJob] = useState<ParserInstallJob | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setSelected(currentModel);
    setError(null);
  }, [currentModel, open]);

  useEffect(() => {
    if (
      !open ||
      !installJob ||
      !onPollInstall ||
      (installJob.status !== "queued" && installJob.status !== "running")
    ) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const snap = await onPollInstall(installJob.job_id);
        setInstallJob(snap);
        if (snap.status === "completed") {
          await onInstalledRefresh?.();
          setSelected(snap.model_id);
        } else if (snap.status === "failed") {
          setError(snap.error || "Parser installation failed.");
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to check installation progress.");
      }
    }, 800);
    return () => window.clearInterval(timer);
  }, [open, installJob, onPollInstall, onInstalledRefresh]);

  if (!open) return null;

  const isInstalling =
    installJob !== null && (installJob.status === "queued" || installJob.status === "running");

  const handleApply = async () => {
    if (readOnly) {
      onClose();
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onSelectModel(selected, selected === "en_core_web_trf" && useCuda ? "onnx_cuda" : "auto");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update parser.");
    } finally {
      setBusy(false);
    }
  };

  const handleInstall = async (modelId: string) => {
    if (!onStartInstall) return;
    setError(null);
    try {
      const started = await onStartInstall(modelId, modelId === "en_core_web_trf" ? useCuda : false);
      setInstallJob(started);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start model installation.");
    }
  };

  const isGpu = currentBackend === "onnx_dml" || currentBackend === "onnx_cuda";
  const backendTooltip =
    currentBackend === "onnx_dml"
      ? "GPU accelerated (ONNX DirectML)"
      : currentBackend === "onnx_cuda"
        ? "GPU accelerated (ONNX CUDA)"
        : currentBackend === "onnx_cpu"
          ? "CPU (ONNX)"
          : currentBackend === "pytorch"
            ? "CPU (PyTorch)"
            : "CPU";

  const handleImmediateSelect = async (modelId: string) => {
    setSelected(modelId);
    if (!immediateSelect || readOnly) return;
    setBusy(true);
    setError(null);
    try {
      await onSelectModel(modelId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update parser.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="sl-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={dialogLabel}
    >
      <div className="sl-modal" style={{ maxWidth: 640 }}>
        <div className="sl-row" style={{ justifyContent: "space-between" }}>
          <h3 style={{ margin: 0 }}>{dialogLabel}</h3>
          <button type="button" className="sl-btn" onClick={onClose}>
            Close
          </button>
        </div>

        <p style={{ fontSize: "0.86rem", color: "var(--muted)", marginTop: "0.5rem" }}>
          Active parser: <strong style={{ color: "var(--text)" }}>{currentModel}</strong>{" "}
          <span className="st-badge st-badge-accent" title={backendTooltip}>
            {isGpu ? "GPU" : "CPU"}
          </span>{" "}
          (<span className="st-code">{currentBackend}</span>)
        </p>

        {error && <div className="sl-banner sl-banner-error">{error}</div>}

        {installJob && (
          <div className="sl-card" style={{ padding: "0.65rem 0.8rem", marginBottom: "0.75rem" }}>
            <div className="sl-row" style={{ justifyContent: "space-between", fontSize: "0.82rem" }}>
              <strong>
                {installJob.model_id}: {installJob.stage}
              </strong>
              <span>{Math.round(installJob.progress * 100)}%</span>
            </div>
            <div className="sl-progress-track" style={{ marginTop: "0.35rem" }}>
              {isInstalling ? (
                <div className="sl-progress-bar-indeterminate" />
              ) : (
                <div
                  className="sl-progress-bar"
                  style={{ width: `${Math.round(installJob.progress * 100)}%` }}
                />
              )}
            </div>
            {installJob.message && (
              <div style={{ fontSize: "0.76rem", color: "var(--muted)", marginTop: "0.3rem" }}>
                {installJob.message}
              </div>
            )}
          </div>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", marginTop: "0.5rem" }}>
          {options.map((opt) => {
            const isActiveChoice = selected === opt.id;
            return (
              <div
                key={opt.id}
                className={`sl-option-row ${isActiveChoice ? "selected" : ""}`}
                style={{
                  flexDirection: "column",
                  alignItems: "stretch",
                  cursor: opt.installed && !readOnly ? "pointer" : "default",
                  opacity: opt.installed || !readOnly ? 1 : 0.72
                }}
                onClick={() => {
                  if (opt.installed && !readOnly) void handleImmediateSelect(opt.id);
                }}
              >
                <div className="sl-row" style={{ justifyContent: "space-between", gap: "0.5rem" }}>
                  <label
                    className="sl-row"
                    style={{ gap: "0.45rem", cursor: "inherit" }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    {!readOnly && (
                      <input
                        type="radio"
                        name="sl-parser-model"
                        value={opt.id}
                        disabled={!opt.installed || busy}
                        checked={isActiveChoice}
                        onChange={() => void handleImmediateSelect(opt.id)}
                      />
                    )}
                    <span style={{ fontWeight: 600, fontSize: "0.9rem" }}>{opt.label}</span>
                  </label>
                  <div className="sl-row" style={{ gap: "0.35rem" }}>
                    {opt.installed ? (
                      <span className="sl-licence-pill">
                        {opt.id === currentModel ? "Active" : "Installed"}
                      </span>
                    ) : !readOnly && onStartInstall ? (
                      <button
                        type="button"
                        className="sl-btn sl-btn-primary"
                        style={{ padding: "0.2rem 0.6rem", fontSize: "0.78rem" }}
                        disabled={isInstalling}
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleInstall(opt.id);
                        }}
                      >
                        {isInstalling && installJob?.model_id === opt.id
                          ? "Installing…"
                          : "Install Model"}
                      </button>
                    ) : (
                      <span className="sl-licence-pill">Not installed</span>
                    )}
                    {opt.download_size_hint && (
                      <span className="sl-licence-pill">{opt.download_size_hint}</span>
                    )}
                  </div>
                </div>

                <div style={{ fontSize: "0.82rem", color: "var(--muted)", marginTop: "0.25rem" }}>
                  {opt.summary}
                </div>
                <div
                  style={{
                    fontSize: "0.78rem",
                    marginTop: "0.2rem",
                    color: opt.is_warning ? "var(--warn-ink, #b45309)" : "var(--muted)"
                  }}
                >
                  {opt.caveat}
                </div>

                {opt.id === "en_core_web_trf" && !readOnly && nvidiaGpuDetected && (
                  <label
                    className="sl-row"
                    style={{
                      gap: "0.4rem",
                      marginTop: "0.4rem",
                      fontSize: "0.8rem",
                      paddingTop: "0.35rem",
                      borderTop: "1px dashed var(--border)"
                    }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <input
                      type="checkbox"
                      checked={useCuda}
                      disabled={isInstalling}
                      onChange={(e) => setUseCuda(e.target.checked)}
                    />
                    <span>
                      Use NVIDIA CUDA acceleration
                      {gpuName ? ` (${gpuName})` : ""} — larger download (~900 MB with CUDA 12
                      runtime; leave unchecked for DirectML/CPU)
                    </span>
                  </label>
                )}
              </div>
            );
          })}
        </div>

        {overlayDir && (
          <p style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: "0.75rem" }}>
            Shared overlay location: <span className="st-code">{overlayDir}</span>
          </p>
        )}

        <div className="sl-row" style={{ justifyContent: "flex-end", gap: "0.5rem", marginTop: "0.9rem" }}>
          <button type="button" className="sl-btn" onClick={onClose} disabled={busy}>
            {readOnly ? "Close" : "Cancel"}
          </button>
          {!readOnly && !immediateSelect && (
            <button
              type="button"
              className="sl-btn sl-btn-primary"
              disabled={busy || !options.find((o) => o.id === selected)?.installed}
              onClick={() => void handleApply()}
            >
              {busy ? "Switching…" : "Use Selected Parser"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
