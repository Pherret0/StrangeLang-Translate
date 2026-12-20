import React, { useEffect, useRef, useState } from "react";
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

  const onPollInstallRef = useRef(onPollInstall);
  const onInstalledRefreshRef = useRef(onInstalledRefresh);
  const onSelectModelRef = useRef(onSelectModel);
  onPollInstallRef.current = onPollInstall;
  onInstalledRefreshRef.current = onInstalledRefresh;
  onSelectModelRef.current = onSelectModel;

  useEffect(() => {
    setSelected(currentModel);
    setError(null);
  }, [currentModel, open]);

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

  const installJobId = installJob?.job_id ?? null;
  const installJobStatus = installJob?.status ?? null;

  useEffect(() => {
    if (
      !open ||
      !installJobId ||
      !onPollInstallRef.current ||
      (installJobStatus !== "queued" && installJobStatus !== "running")
    ) {
      return;
    }
    let unmounted = false;
    let inFlight = false;
    const timer = window.setInterval(async () => {
      if (unmounted || inFlight || !onPollInstallRef.current) return;
      inFlight = true;
      try {
        const snap = await onPollInstallRef.current(installJobId);
        if (unmounted) return;
        setInstallJob(snap);
        if (snap.status === "completed") {
          window.clearInterval(timer);
          await onInstalledRefreshRef.current?.();
          if (unmounted) return;
          setSelected(snap.model_id);
          setBusy(true);
          try {
            const backend =
              snap.model_id === "en_core_web_trf" && snap.use_cuda ? "onnx_cuda" : "auto";
            await onSelectModelRef.current(snap.model_id, backend);
            await onInstalledRefreshRef.current?.();
          } catch (selectErr) {
            if (!unmounted) {
              setError(
                selectErr instanceof Error
                  ? selectErr.message
                  : "Model installed, but failed to activate it."
              );
            }
          } finally {
            if (!unmounted) setBusy(false);
          }
        } else if (snap.status === "failed") {
          window.clearInterval(timer);
          setError(snap.error || "Parser installation failed.");
        }
      } catch (err) {
        if (!unmounted) {
          setError(err instanceof Error ? err.message : "Failed to check installation progress.");
        }
      } finally {
        inFlight = false;
      }
    }, 800);
    return () => {
      unmounted = true;
      window.clearInterval(timer);
    };
  }, [open, installJobId, installJobStatus]);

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
      const backend = modelId === "en_core_web_trf" && useCuda ? "onnx_cuda" : "auto";
      await onSelectModel(modelId, backend);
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
      onClick={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <div className="sl-modal" style={{ maxWidth: 640 }}>
        <div className="sl-modal-header">
          <h3 style={{ margin: 0, fontSize: "1rem" }}>{dialogLabel}</h3>
          <button type="button" className="sl-btn" onClick={onClose} disabled={busy}>
            Close
          </button>
        </div>

        <div className="sl-modal-body" style={{ gap: "0.7rem" }}>
          <p style={{ fontSize: "0.86rem", color: "var(--text-muted)", margin: 0 }}>
            Active parser: <strong style={{ color: "var(--text)" }}>{currentModel}</strong>{" "}
            <span className="st-badge st-badge-accent" title={backendTooltip}>
              {isGpu ? "GPU" : "CPU"}
            </span>{" "}
            (<span className="st-code">{currentBackend}</span>)
          </p>

          {error && <div className="sl-banner sl-banner-error">{error}</div>}

          {installJob && (
            <div className="sl-card" style={{ padding: "0.65rem 0.8rem" }}>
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
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: "0.3rem" }}>
                  {installJob.message}
                </div>
              )}
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
            {options.map((opt) => {
              const isActiveChoice = selected === opt.id;
              return (
                <div
                  key={opt.id}
                  className={`sl-option-row ${isActiveChoice ? "selected" : ""}`}
                  style={{
                    flexDirection: "column",
                    alignItems: "stretch",
                    padding: "0.55rem 0.7rem",
                    gap: "0.2rem",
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
                    <div className="sl-row" style={{ gap: "0.35rem", flexShrink: 0 }}>
                      {opt.installed ? (
                        <span className="sl-licence-pill" style={{ cursor: "default" }}>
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
                        <span className="sl-licence-pill" style={{ cursor: "default" }}>
                          Not installed
                        </span>
                      )}
                      {opt.download_size_hint && (
                        <span className="sl-licence-pill" style={{ cursor: "default" }}>
                          {opt.download_size_hint}
                        </span>
                      )}
                    </div>
                  </div>

                  <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                    {opt.summary}
                  </div>
                  <div
                    style={{
                      fontSize: "0.78rem",
                      color: opt.is_warning ? "var(--warn-text, #b45309)" : "var(--text-muted)"
                    }}
                  >
                    {opt.caveat}
                  </div>

                  {opt.id === "en_core_web_trf" && !readOnly && nvidiaGpuDetected && (
                    <label
                      className="sl-row"
                      style={{
                        gap: "0.4rem",
                        marginTop: "0.3rem",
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
            <p
              style={{
                fontSize: "0.75rem",
                color: "var(--text-muted)",
                margin: 0,
                wordBreak: "break-all"
              }}
            >
              Shared overlay location: <span className="st-code">{overlayDir}</span>
            </p>
          )}
        </div>

        {!readOnly && !immediateSelect && (
          <div className="sl-modal-footer" style={{ justifyContent: "flex-end" }}>
            <button
              type="button"
              className="sl-btn sl-btn-primary"
              disabled={busy || !options.find((o) => o.id === selected)?.installed}
              onClick={() => void handleApply()}
            >
              {busy ? "Switching…" : "Use Selected Parser"}
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
