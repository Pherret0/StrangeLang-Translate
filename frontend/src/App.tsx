import React, { useCallback, useEffect, useMemo, useState } from "react";
import { TranslatorApiClient } from "./api/client";
import { LicenceModal } from "./components/LicenceModal";
import { PackBar } from "./components/PackBar";
import { TranslatorWorkspace } from "./components/TranslatorWorkspace";
import { listLocalPackBlobs } from "./storage/ephemeralPacks";
import type { PackSummary, TranslatorCapabilities } from "./types/translator";

const DEFAULT_CAPABILITIES: TranslatorCapabilities = {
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

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>(resolveInitialTheme);
  const [capabilities, setCapabilities] = useState<TranslatorCapabilities>(DEFAULT_CAPABILITIES);
  const [packs, setPacks] = useState<PackSummary[]>([]);
  const [activePackId, setActivePackId] = useState<string>("");
  const [isUploading, setIsUploading] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [licenceModalOpen, setLicenceModalOpen] = useState(false);

  const apiClient = useMemo(
    () =>
      new TranslatorApiClient("", (oldPackId, newPack) => {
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
    let cancelled = false;
    async function bootstrap() {
      try {
        const [caps, serverPacks] = await Promise.all([
          apiClient.getConfig(),
          apiClient.listPacks()
        ]);
        if (cancelled) return;
        setCapabilities(caps);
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
      } catch (err) {
        if (!cancelled) {
          setBannerError(err instanceof Error ? err.message : "Could not load translator configuration.");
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
          <h1>StrangeLang Translator</h1>
          <span className="sl-badge-oss">Read-Only .slang Runtime</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
          {capabilities.parser_model && (
            <span
              className="sl-badge-oss"
              title={`Active English parser: ${formatParserShortName(capabilities.parser_model)} (${capabilities.parser_model}, ${formatParserBackendTooltip(capabilities.parser_backend)})`}
            >
              {formatParserBadge(capabilities.parser_model, capabilities.parser_backend)}
            </span>
          )}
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
          onDeletePack={(id) => void handleDeletePack(id)}
          onOpenLicence={() => setLicenceModalOpen(true)}
        />

        <TranslatorWorkspace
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
    </div>
  );
};

export default App;
