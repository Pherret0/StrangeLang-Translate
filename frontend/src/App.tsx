import React, { useCallback, useEffect, useMemo, useState } from "react";
import { TranslateApiClient } from "./api/client";
import { IpaFontModal, type IpaReadoutFontChoice, type IpaUiFontChoice } from "./components/IpaFontModal";
import { LicenceModal } from "./components/LicenceModal";
import { OfflineDictionaryModal } from "./components/OfflineDictionaryModal";
import { PackBar } from "./components/PackBar";
import { ParserModal } from "./components/ParserModal";
import { TranslateWorkspace } from "./components/TranslateWorkspace";
import { listLocalPackBlobs } from "./storage/ephemeralPacks";
import type {
  OfflineDictionaryStatus,
  PackSummary,
  ParserOptionsResponse,
  TranslateCapabilities,
  UpdateCheckResponse
} from "./types/translate";
import { isTauriRuntime, openExternalUrl, pickOpenFile } from "./utils/nativeDialog";

const DEFAULT_CAPABILITIES: TranslateCapabilities = {
  allow_pack_upload: true,
  max_text_chars: 50000,
  max_file_upload_mb: 2,
  max_pack_upload_mb: 25,
  pack_idle_ttl_seconds: 1800,
  kaikki_offline_mounted: false,
  live_kaikki_enabled: true
};

type ThemeMode = "light" | "dark";

function resolveInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem("strangelang_theme");
    if (saved === "light" || saved === "dark") return saved;
    if (window.matchMedia?.("(prefers-color-scheme: dark)").matches) return "dark";
  } catch {
    // Ignore storage access restrictions
  }
  return "light";
}

function formatParserShortName(model?: string): string {
  switch (model) {
    case "en_core_web_trf":
      return "Best Accuracy";
    case "en_core_web_md":
      return "Fast & Balanced";
    case "en_core_web_lg":
      return "Large Vocabulary";
    case "en_core_web_sm":
      return "Lightweight / Legacy";
    default:
      return model || "";
  }
}

function formatParserBackendShort(backend?: string): string {
  return backend === "onnx_dml" || backend === "onnx_cuda" ? "GPU" : "CPU";
}

function formatParserBackendTooltip(backend?: string): string {
  switch (backend) {
    case "onnx_dml":
      return "GPU accelerated (ONNX DirectML)";
    case "onnx_cuda":
      return "GPU accelerated (ONNX CUDA)";
    case "onnx_cpu":
      return "CPU (ONNX)";
    case "pytorch":
      return "CPU (PyTorch)";
    default:
      return "CPU";
  }
}

function formatParserBadge(model?: string, backend?: string): string | null {
  if (!model) return null;
  return `Parser: ${formatParserShortName(model)} (${formatParserBackendShort(backend)})`;
}

function resolveInitialIpaUiFont(): IpaUiFontChoice {
  try {
    const saved = window.localStorage.getItem("strangelang_ipa_ui_font");
    if (saved === "andika" || saved === "gentium" || saved === "system") return saved;
  } catch {
    // Ignore storage access restrictions
  }
  return "andika";
}

function resolveInitialIpaReadoutFont(): IpaReadoutFontChoice {
  try {
    const saved = window.localStorage.getItem("strangelang_ipa_readout_font");
    if (saved === "gentium" || saved === "andika" || saved === "system") return saved;
  } catch {
    // Ignore storage access restrictions
  }
  return "gentium";
}

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>(resolveInitialTheme);
  const [ipaUiFont, setIpaUiFont] = useState<IpaUiFontChoice>(resolveInitialIpaUiFont);
  const [ipaReadoutFont, setIpaReadoutFont] = useState<IpaReadoutFontChoice>(resolveInitialIpaReadoutFont);
  const [ipaFontModalOpen, setIpaFontModalOpen] = useState(false);
  const [capabilities, setCapabilities] = useState<TranslateCapabilities>(DEFAULT_CAPABILITIES);
  const [packs, setPacks] = useState<PackSummary[]>([]);
  const [activePackId, setActivePackId] = useState<string>("");
  const [isUploading, setIsUploading] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [licenceModalOpen, setLicenceModalOpen] = useState(false);
  const [parserModalOpen, setParserModalOpen] = useState(false);
  const [parserInfo, setParserInfo] = useState<ParserOptionsResponse | null>(null);
  const [dictModalOpen, setDictModalOpen] = useState(false);
  const [dictStatus, setDictStatus] = useState<OfflineDictionaryStatus | null>(null);
  const [updateInfo, setUpdateInfo] = useState<UpdateCheckResponse | null>(null);
  const [openPathModalOpen, setOpenPathModalOpen] = useState(false);
  const [manualPackPath, setManualPackPath] = useState("");

  const apiClient = useMemo(
    () =>
      new TranslateApiClient("", (oldPackId, newPack) => {
        setPacks((prev) => prev.map((p) => (p.pack_id === oldPackId ? newPack : p)));
        setActivePackId((cur) => (cur === oldPackId ? newPack.pack_id : cur));
      }),
    []
  );

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("strangelang_theme", theme);
    } catch {
      // Ignore storage access restrictions
    }
  }, [theme]);

  useEffect(() => {
    document.documentElement.setAttribute("data-ipa-ui-font", ipaUiFont);
    try {
      window.localStorage.setItem("strangelang_ipa_ui_font", ipaUiFont);
    } catch {
      // Ignore storage access restrictions
    }
  }, [ipaUiFont]);

  useEffect(() => {
    document.documentElement.setAttribute("data-ipa-readout-font", ipaReadoutFont);
    try {
      window.localStorage.setItem("strangelang_ipa_readout_font", ipaReadoutFont);
    } catch {
      // Ignore storage access restrictions
    }
  }, [ipaReadoutFont]);

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      try {
        const [caps, serverPacks] = await Promise.all([
          apiClient.getConfig(),
          apiClient.listPacks()
        ]);
        if (cancelled) return;
        setCapabilities(caps);
        if (caps.local_desktop_mode) {
          if (caps.ipa_ui_font) setIpaUiFont(caps.ipa_ui_font);
          if (caps.ipa_readout_font) setIpaReadoutFont(caps.ipa_readout_font);
        }
        let merged = [...serverPacks];

        // Restore browser-local packs cached in IndexedDB if server session lost them after restart
        if (caps.allow_pack_upload) {
          const cached = await listLocalPackBlobs();
          const knownIds = new Set(merged.map((p) => p.pack_id));
          for (const blob of cached) {
            if (!knownIds.has(blob.packId)) {
              try {
                const uploaded = await apiClient.uploadBuffer(blob.data, blob.filename);
                merged.push(uploaded);
              } catch {
                // Skip invalid or oversized stale local blob
              }
            }
          }
        }
        if (cancelled) return;
        setPacks(merged);
        if (merged.length > 0) {
          setActivePackId(merged[0].pack_id);
        }
        if (caps.local_desktop_mode) {
          try {
            const upd = await apiClient.checkForUpdates();
            if (!cancelled) setUpdateInfo(upd);
          } catch {
            // Update checks are non-fatal
          }
        }
      } catch (err) {
        if (!cancelled) {
          setBannerError(err instanceof Error ? err.message : "Could not load StrangeLang Translate configuration.");
        }
      }
    }
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, [apiClient]);

  const activePack = useMemo(
    () => packs.find((p) => p.pack_id === activePackId) ?? packs[0] ?? null,
    [packs, activePackId]
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      setIsUploading(true);
      setBannerError(null);
      try {
        const loaded = await apiClient.uploadPack(file);
        setPacks((prev) => [...prev, loaded]);
        setActivePackId(loaded.pack_id);
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : "Failed to load .slang pack.");
      } finally {
        setIsUploading(false);
      }
    },
    [apiClient]
  );

  const openLocalPath = useCallback(
    async (filePath: string) => {
      if (!filePath.trim()) return;
      setIsUploading(true);
      setBannerError(null);
      try {
        const loaded = await apiClient.openLocalPack(filePath.trim());
        setPacks((prev) => {
          const rest = prev.filter((p) => p.pack_id !== loaded.pack_id);
          return [...rest, loaded];
        });
        setActivePackId(loaded.pack_id);
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : "Failed to open local .slang file.");
      } finally {
        setIsUploading(false);
      }
    },
    [apiClient]
  );

  useEffect(() => {
    if (!capabilities.local_desktop_mode || !isTauriRuntime()) return;
    let unlisten: (() => void) | null = null;
    void (async () => {
      try {
        const { listen } = await import("@tauri-apps/api/event");
        unlisten = await listen<string>("open-slang-file", (event) => {
          if (typeof event.payload === "string" && event.payload.trim()) {
            void openLocalPath(event.payload);
          }
        });
      } catch {
        // Ignore outside Tauri
      }
    })();
    return () => {
      unlisten?.();
    };
  }, [capabilities.local_desktop_mode, openLocalPath]);

  const handleOpenLocalFile = useCallback(async () => {
    if (isTauriRuntime()) {
      const chosen = await pickOpenFile({
        title: "Open .slang Language Pack",
        filters: [{ name: "StrangeLang Language Pack", extensions: ["slang"] }]
      });
      if (chosen) {
        await openLocalPath(chosen);
      }
      return;
    }
    setManualPackPath("");
    setOpenPathModalOpen(true);
  }, [openLocalPath]);

  const handleOpenParserModal = useCallback(async () => {
    if (!capabilities.local_desktop_mode) return;
    try {
      const opts = await apiClient.getLocalParserOptions();
      setParserInfo(opts);
      setParserModalOpen(true);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load parser options.");
    }
  }, [apiClient, capabilities.local_desktop_mode]);

  const handleOpenDictModal = useCallback(async () => {
    if (!capabilities.local_desktop_mode) return;
    try {
      const st = await apiClient.getLocalOfflineDictionary();
      setDictStatus(st);
      setDictModalOpen(true);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load offline dictionary status.");
    }
  }, [apiClient, capabilities.local_desktop_mode]);

  const handleDeletePack = useCallback(
    async (packId: string) => {
      await apiClient.deletePack(packId);
      setPacks((prev) => {
        const next = prev.filter((p) => p.pack_id !== packId);
        if (activePackId === packId) {
          setActivePackId(next[0]?.pack_id ?? "");
        }
        return next;
      });
    },
    [apiClient, activePackId]
  );

  return (
    <div className="sl-shell">
      <header className="sl-header">
        <div className="sl-brand">
          <h1>StrangeLang Translate</h1>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
          {capabilities.local_desktop_mode && (
            <button
              type="button"
              className="sl-btn"
              onClick={() => void handleOpenDictModal()}
              title="Manage local offline Kaikki pronunciation dictionary (kaikki_en.sqlite)"
            >
              {capabilities.kaikki_offline_mounted
                ? "Offline Dictionary (Mounted)"
                : "Offline Dictionary"}
            </button>
          )}
          {capabilities.parser_model &&
            (capabilities.local_desktop_mode ? (
              <button
                type="button"
                className="sl-btn"
                onClick={() => void handleOpenParserModal()}
                title={`Configure English grammar parser (${formatParserShortName(capabilities.parser_model)} — ${formatParserBackendTooltip(capabilities.parser_backend)})`}
              >
                {formatParserBadge(capabilities.parser_model, capabilities.parser_backend)}
              </button>
            ) : (
              <span
                className="sl-badge-oss"
                title={`Active English parser: ${formatParserShortName(capabilities.parser_model)} (${capabilities.parser_model}, ${formatParserBackendTooltip(capabilities.parser_backend)})`}
              >
                {formatParserBadge(capabilities.parser_model, capabilities.parser_backend)}
              </span>
            ))}
          <button
            type="button"
            className="sl-btn"
            onClick={() => setIpaFontModalOpen(true)}
            title="Choose bundled SIL OFL fonts for IPA charts and transcription readouts"
          >
            IPA Fonts
          </button>
          <button
            type="button"
            className="sl-btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            aria-label="Toggle theme"
          >
            {theme === "light" ? "Dark Mode" : "Light Mode"}
          </button>
        </div>
      </header>

      <main className="sl-main">
        {capabilities.local_desktop_mode &&
          updateInfo?.update_available &&
          updateInfo.latest_version &&
          updateInfo.latest_version !== updateInfo.dismissed_update_version && (
            <div className="sl-banner" role="status">
              <span>
                New version <strong>v{updateInfo.latest_version}</strong> is available (currently v
                {updateInfo.current_version}).
              </span>
              <div className="sl-row" style={{ gap: "0.4rem" }}>
                {updateInfo.release_url && (
                  <button
                    type="button"
                    className="sl-btn sl-btn-primary"
                    onClick={() => openExternalUrl(updateInfo.release_url!)}
                  >
                    View Release
                  </button>
                )}
                <button
                  type="button"
                  className="sl-btn"
                  onClick={() => {
                    const ver = updateInfo.latest_version!;
                    setUpdateInfo((prev) => (prev ? { ...prev, dismissed_update_version: ver } : prev));
                    void apiClient.updatePreferences({ dismissed_update_version: ver });
                  }}
                >
                  Dismiss
                </button>
                <button
                  type="button"
                  className="sl-btn"
                  onClick={() => {
                    setUpdateInfo((prev) =>
                      prev ? { ...prev, check_for_updates: false, update_available: false } : prev
                    );
                    void apiClient.updatePreferences({ check_for_updates: false });
                  }}
                >
                  Don&apos;t check for updates
                </button>
              </div>
            </div>
          )}

        {bannerError && (
          <div className="sl-banner sl-banner-error" role="alert">
            <span>{bannerError}</span>
            <button type="button" className="sl-btn" onClick={() => setBannerError(null)}>
              Dismiss
            </button>
          </div>
        )}

        <PackBar
          packs={packs}
          activePack={activePack}
          capabilities={capabilities}
          isUploading={isUploading}
          onSelectPack={setActivePackId}
          onUploadFile={(f) => void handleUploadFile(f)}
          onOpenLocalFile={() => void handleOpenLocalFile()}
          onDeletePack={(id) => void handleDeletePack(id)}
          onOpenLicence={() => setLicenceModalOpen(true)}
        />

        <TranslateWorkspace
          activePack={activePack}
          capabilities={capabilities}
          apiClient={apiClient}
        />
      </main>

      <LicenceModal
        pack={activePack}
        isOpen={licenceModalOpen}
        onClose={() => setLicenceModalOpen(false)}
      />

      <IpaFontModal
        open={ipaFontModalOpen}
        onClose={() => setIpaFontModalOpen(false)}
        uiFont={ipaUiFont}
        readoutFont={ipaReadoutFont}
        onChangeFonts={(next) => {
          setIpaUiFont(next.uiFont);
          setIpaReadoutFont(next.readoutFont);
          if (capabilities.local_desktop_mode) {
            void apiClient
              .updatePreferences({
                ipa_ui_font: next.uiFont,
                ipa_readout_font: next.readoutFont
              })
              .catch(() => {
                // LocalStorage already holds the choice
              });
          }
        }}
      />

      {parserInfo && (
        <ParserModal
          open={parserModalOpen}
          onClose={() => setParserModalOpen(false)}
          options={parserInfo.models}
          currentModel={parserInfo.current_model}
          currentBackend={parserInfo.current_backend}
          nvidiaGpuDetected={Boolean(parserInfo.nvidia_gpu?.detected)}
          gpuName={parserInfo.nvidia_gpu?.name}
          overlayDir={parserInfo.overlay_dir}
          onSelectModel={async (modelId, backend) => {
            const res = await apiClient.selectLocalParser(modelId, backend);
            setCapabilities((prev) => ({
              ...prev,
              parser_model: res.current_model,
              parser_backend: res.current_backend
            }));
            setParserInfo((prev) =>
              prev
                ? {
                    ...prev,
                    current_model: res.current_model,
                    current_backend: res.current_backend
                  }
                : prev
            );
          }}
          onStartInstall={(modelId, useCuda) => apiClient.installLocalParser(modelId, useCuda)}
          onPollInstall={(jobId) => apiClient.getLocalParserInstallStatus(jobId)}
          onInstalledRefresh={async () => {
            const fresh = await apiClient.getLocalParserOptions();
            setParserInfo(fresh);
          }}
        />
      )}

      <OfflineDictionaryModal
        open={dictModalOpen}
        onClose={() => setDictModalOpen(false)}
        status={dictStatus}
        onMount={(path) => apiClient.mountLocalOfflineDictionary(path)}
        onUnmount={() => apiClient.unmountLocalOfflineDictionary()}
        onStartBuild={(inputPath, outputPath) =>
          apiClient.buildLocalOfflineDictionary(inputPath, outputPath)
        }
        onPollBuild={(jobId) => apiClient.getLocalOfflineDictionaryBuildStatus(jobId)}
        onStatusChanged={(next) => {
          setDictStatus(next);
          setCapabilities((prev) => ({
            ...prev,
            kaikki_offline_mounted: next.mounted,
            kaikki_offline_path: next.path,
            kaikki_entry_count: next.entry_count
          }));
        }}
      />

      {openPathModalOpen && (
        <div
          className="sl-modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Open Local .slang Pack"
          onClick={(e) => {
            if (e.target === e.currentTarget) setOpenPathModalOpen(false);
          }}
        >
          <div className="sl-modal" style={{ maxWidth: 480 }}>
            <div className="sl-modal-header">
              <h3 style={{ margin: 0, fontSize: "1rem" }}>Open Local .slang File</h3>
              <button type="button" className="sl-btn" onClick={() => setOpenPathModalOpen(false)}>
                Close
              </button>
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                setOpenPathModalOpen(false);
                void openLocalPath(manualPackPath);
              }}
            >
              <div className="sl-modal-body" style={{ gap: "0.75rem" }}>
                <input
                  type="text"
                  className="sl-input"
                  style={{ width: "100%" }}
                  value={manualPackPath}
                  onChange={(e) => setManualPackPath(e.target.value)}
                  placeholder="C:\path\to\language.slang"
                  autoFocus
                />
              </div>
              <div className="sl-modal-footer" style={{ justifyContent: "flex-end" }}>
                <button type="submit" className="sl-btn sl-btn-primary">
                  Open
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
