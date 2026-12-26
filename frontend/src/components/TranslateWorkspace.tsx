import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { TranslateApiClient } from "../api/client";
import type {
  LexicalRegister,
  PackSummary,
  TranslateResponse,
  TranslateCapabilities
} from "../types/translate";
import { AmbiguityDrawer } from "./AmbiguityDrawer";

export interface TranslateWorkspaceProps {
  activePack: PackSummary | null;
  capabilities: TranslateCapabilities;
  apiClient: TranslateApiClient;
  beforeToolbarSlot?: React.ReactNode;
  extraToolbarSlot?: React.ReactNode;
  replaceOutputSlot?: (
    result: TranslateResponse | null,
    opts: { showIpa: boolean; isTranslating: boolean }
  ) => React.ReactNode | null;
  extraOutputSlot?: (result: TranslateResponse | null) => React.ReactNode;
  externalTrigger?: number;
}

export const TranslateWorkspace: React.FC<TranslateWorkspaceProps> = ({
  activePack,
  capabilities,
  apiClient,
  beforeToolbarSlot,
  extraToolbarSlot,
  replaceOutputSlot,
  extraOutputSlot,
  externalTrigger
}) => {
  const languageOptions = useMemo(() => {
    const langs = activePack?.languages ?? [];
    return [
      { id: "english", label: "English" },
      ...langs.map((l) => ({ id: l.node_id, label: `${l.name} (${l.node_id})` }))
    ];
  }, [activePack]);

  const [sourceLang, setSourceLang] = useState("english");
  const [targetLang, setTargetLang] = useState("");
  const [registerChoice, setRegisterChoice] = useState<LexicalRegister>("neutral");
  const [askBeforeTranslating, setAskBeforeTranslating] = useState(false);
  const [showIpa, setShowIpa] = useState(false);
  const [includeIpaDownload, setIncludeIpaDownload] = useState(false);

  const [inputText, setInputText] = useState("");
  const [manualTags, setManualTags] = useState<Record<string, string>>({});
  const [result, setResult] = useState<TranslateResponse | null>(null);
  const [isTranslating, setIsTranslating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [showOovDetails, setShowOovDetails] = useState(false);
  const [copyToast, setCopyToast] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const prevTriggerRef = useRef<number | undefined>(externalTrigger);

  // Sync valid language selections when active pack changes
  useEffect(() => {
    if (!activePack) {
      setTargetLang("");
      return;
    }
    const validIds = new Set(languageOptions.map((o) => o.id));
    if (!validIds.has(sourceLang)) {
      setSourceLang("english");
    }
    const nonEn = activePack.languages;
    const defaultDst = nonEn[nonEn.length - 1]?.node_id ?? "";
    if (!targetLang || !validIds.has(targetLang) || targetLang === sourceLang) {
      setTargetLang(defaultDst !== sourceLang ? defaultDst : "english");
    }
    setResult(null);
    setManualTags({});
  }, [activePack?.pack_id]);

  const availableRegisters = useMemo<LexicalRegister[]>(() => {
    if (!activePack) return ["neutral"];
    const targetNode = activePack.languages.find((l) => l.node_id === targetLang);
    if (targetNode && targetNode.registers.length > 0) {
      return targetNode.registers;
    }
    return ["neutral"];
  }, [activePack, targetLang]);

  useEffect(() => {
    if (!availableRegisters.includes(registerChoice)) {
      setRegisterChoice(availableRegisters[0] ?? "neutral");
    }
  }, [availableRegisters, registerChoice]);

  const handleSwap = useCallback(() => {
    setSourceLang(targetLang);
    setTargetLang(sourceLang);
    setManualTags({});
    if (result?.text) {
      setInputText(result.text);
      setResult(null);
    }
  }, [sourceLang, targetLang, result]);

  const runTranslate = useCallback(
    async (
      overrideTags?: Record<string, string>,
      overrideIpa?: boolean
    ) => {
      if (!activePack || !targetLang || !inputText.trim()) return;
      if (sourceLang === targetLang) {
        setErrorMsg("Source and target languages must be different.");
        return;
      }
      setIsTranslating(true);
      setErrorMsg(null);
      try {
        const effectiveTags = overrideTags ?? manualTags;
        const res = await apiClient.translate({
          pack_id: activePack.pack_id,
          source_lang: sourceLang,
          target_lang: targetLang,
          text: inputText,
          register: targetLang.toLowerCase() === "english" ? null : registerChoice,
          disambiguation_mode: askBeforeTranslating ? "interactive" : "auto_review",
          manual_tags: effectiveTags,
          include_ipa: overrideIpa ?? showIpa
        });
        setResult(res);
        if (askBeforeTranslating && res.status === "needs_disambiguation" && res.unresolved_prompts.length > 0) {
          setDrawerOpen(true);
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Translation failed.");
      } finally {
        setIsTranslating(false);
      }
    },
    [
      activePack,
      apiClient,
      askBeforeTranslating,
      inputText,
      manualTags,
      registerChoice,
      showIpa,
      sourceLang,
      targetLang
    ]
  );

  // When Show IPA toggle changes while a translation is already displayed, fetch IPA immediately if needed
  const handleToggleIpa = async (checked: boolean) => {
    setShowIpa(checked);
    setIncludeIpaDownload(checked);
    if (checked && result && result.ipa === null && inputText.trim() && activePack) {
      await runTranslate(manualTags, true);
    }
  };

  useEffect(() => {
    if (externalTrigger !== undefined && externalTrigger !== prevTriggerRef.current) {
      prevTriggerRef.current = externalTrigger;
      if (activePack && inputText.trim() && targetLang && sourceLang !== targetLang) {
        void runTranslate();
      }
    }
  }, [externalTrigger, activePack, inputText, targetLang, sourceLang, runTranslate]);

  const handleUploadTxt = async (file: File | null) => {
    if (!file || !activePack || !targetLang) return;
    if (file.size > capabilities.max_file_upload_mb * 1024 * 1024) {
      setErrorMsg(`Text file exceeds ${capabilities.max_file_upload_mb} MB limit.`);
      return;
    }
    const content = await file.text();
    setInputText(content.slice(0, capabilities.max_text_chars));
    setIsTranslating(true);
    setErrorMsg(null);
    try {
      const res = await apiClient.translateFile(file, {
        pack_id: activePack.pack_id,
        source_lang: sourceLang,
        target_lang: targetLang,
        register: targetLang.toLowerCase() === "english" ? null : registerChoice,
        disambiguation_mode: askBeforeTranslating ? "interactive" : "auto_review",
        manual_tags: manualTags,
        include_ipa: showIpa
      });
      setResult(res);
      if (askBeforeTranslating && res.status === "needs_disambiguation" && res.unresolved_prompts.length > 0) {
        setDrawerOpen(true);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "File translation failed.");
    } finally {
      setIsTranslating(false);
    }
  };

  const handleCopy = async (txt: string, label: string) => {
    if (!txt) return;
    try {
      await navigator.clipboard?.writeText(txt);
      setCopyToast(`${label} copied`);
      window.setTimeout(() => setCopyToast(null), 1600);
    } catch {
      setCopyToast("Copy unavailable in browser");
    }
  };

  const handleDownloadTxt = () => {
    if (!result?.text) return;
    let payload = result.text;
    if (includeIpaDownload && result.ipa) {
      payload += `\n\n--- IPA ---\n${result.ipa}\n`;
    }
    const blob = new Blob([payload], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = result.filename
      ? result.filename.replace(/\.txt$/i, "") + `_to_${targetLang}.txt`
      : `translation_${targetLang}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      void runTranslate();
    } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "s") {
      e.preventDefault();
      handleSwap();
    }
  };

  if (!activePack) return null;

  const customOutput = replaceOutputSlot?.(result, { showIpa, isTranslating }) ?? null;

  return (
    <section className="sl-workbench" onKeyDown={handleKeyDown} aria-label="Translate Workspace">
      {beforeToolbarSlot}
      <div className="sl-controls">
        <div className="sl-lang-pair">
          <label htmlFor="sl-src-lang" style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            From
          </label>
          <select
            id="sl-src-lang"
            className="sl-select"
            value={sourceLang}
            onChange={(e) => {
              setSourceLang(e.target.value);
              setManualTags({});
            }}
          >
            {languageOptions.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="sl-btn"
            onClick={handleSwap}
            title="Swap languages (Ctrl+Shift+S)"
            aria-label="Swap languages"
          >
            ⇄ Swap
          </button>

          <label htmlFor="sl-dst-lang" style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            To
          </label>
          <select
            id="sl-dst-lang"
            className="sl-select"
            value={targetLang}
            onChange={(e) => {
              setTargetLang(e.target.value);
              setManualTags({});
            }}
          >
            {languageOptions.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>

          {targetLang.toLowerCase() !== "english" && (
            <>
              <label htmlFor="sl-register" style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginLeft: "0.35rem" }}>
                Register
              </label>
              <select
                id="sl-register"
                className="sl-select"
                value={registerChoice}
                onChange={(e) => setRegisterChoice(e.target.value as LexicalRegister)}
              >
                {availableRegisters.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </>
          )}
        </div>

        <div className="sl-toggles">
          <label>
            <input
              type="checkbox"
              checked={showIpa}
              onChange={(e) => void handleToggleIpa(e.target.checked)}
            />
            Show IPA
          </label>
          <label title="Prompt before displaying output whenever linguistic ambiguity is detected">
            <input
              type="checkbox"
              checked={askBeforeTranslating}
              onChange={(e) => setAskBeforeTranslating(e.target.checked)}
            />
            Ask Before Translating
          </label>
          {extraToolbarSlot}
        </div>
      </div>

      <div className="sl-panes">
        <div className="sl-pane sl-pane-source">
          <textarea
            aria-label="Source text"
            className="sl-textarea"
            placeholder="Enter prose to translate (Ctrl+Enter) or upload a plain-text .txt file..."
            maxLength={capabilities.max_text_chars}
            value={inputText}
            onChange={(e) => {
              setInputText(e.target.value);
              if (Object.keys(manualTags).length > 0) setManualTags({});
            }}
          />
          <div className="sl-pane-footer">
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,text/plain"
                style={{ display: "none" }}
                onChange={(e) => {
                  void handleUploadTxt(e.target.files?.[0] ?? null);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                className="sl-btn"
                onClick={() => fileInputRef.current?.click()}
              >
                Upload .txt
              </button>
              {inputText && (
                <button
                  type="button"
                  className="sl-btn"
                  onClick={() => {
                    setInputText("");
                    setResult(null);
                    setManualTags({});
                  }}
                >
                  Clear
                </button>
              )}
              <span>
                {inputText.length.toLocaleString()} / {capabilities.max_text_chars.toLocaleString()} chars
              </span>
            </div>

            <button
              type="button"
              className="sl-btn sl-btn-primary"
              disabled={isTranslating || !inputText.trim() || !targetLang}
              onClick={() => void runTranslate()}
            >
              {isTranslating ? "Translating..." : "Translate"}
            </button>
          </div>
        </div>

        <div className="sl-pane">
          {customOutput !== null ? (
            customOutput
          ) : (
            <>
              <div className="sl-output-text" data-testid="translation-output">
                {result?.status === "needs_disambiguation" && askBeforeTranslating
                  ? "Awaiting ambiguity selections..."
                  : result?.text || (
                      <span style={{ color: "var(--text-faint)" }}>
                        Translation output will appear here.
                      </span>
                    )}
              </div>

              {showIpa && result?.ipa && (
                <div className="sl-ipa-box ipa-font" data-testid="ipa-output">
                  {result.ipa}
                </div>
              )}
            </>
          )}

          {extraOutputSlot?.(result)}

          <div className="sl-pane-footer">
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.5rem" }}>
              <button
                type="button"
                className="sl-btn"
                disabled={!result?.text}
                onClick={() => void handleCopy(result?.text ?? "", "Text")}
              >
                Copy Text
              </button>
              {showIpa && result?.ipa && (
                <button
                  type="button"
                  className="sl-btn"
                  onClick={() => void handleCopy(result.ipa ?? "", "IPA")}
                >
                  Copy IPA
                </button>
              )}
              <button
                type="button"
                className="sl-btn"
                disabled={!result?.text}
                onClick={handleDownloadTxt}
              >
                Download .txt
              </button>
              {showIpa && result?.ipa && (
                <label
                  style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem", cursor: "pointer" }}
                  title="Append an IPA transcription section when downloading the translation as a .txt file"
                >
                  <input
                    type="checkbox"
                    checked={includeIpaDownload}
                    onChange={(e) => setIncludeIpaDownload(e.target.checked)}
                  />
                  Include IPA in .txt download
                </label>
              )}
              {copyToast && <span style={{ color: "var(--accent)" }}>{copyToast}</span>}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              {result && result.oov_borrowings.length > 0 && (
                <button
                  type="button"
                  className="sl-btn"
                  onClick={() => setShowOovDetails((v) => !v)}
                >
                  OOV Adapted ({result.oov_borrowings.length})
                </button>
              )}
              {result && result.unresolved_prompts.length > 0 && (() => {
                const blockingCount = result.unresolved_prompts.filter(
                  (p) => (p.severity ?? "blocking") === "blocking"
                ).length;
                return blockingCount > 0 ? (
                  <button
                    type="button"
                    className="sl-btn sl-btn-pill-warn"
                    onClick={() => setDrawerOpen(true)}
                  >
                    Review Ambiguities ({blockingCount})
                  </button>
                ) : (
                  <button
                    type="button"
                    className="sl-btn"
                    onClick={() => setDrawerOpen(true)}
                  >
                    Smart Defaults ({result.unresolved_prompts.length})
                  </button>
                );
              })()}
            </div>
          </div>
        </div>
      </div>

      {showOovDetails && result && result.oov_borrowings.length > 0 && (
        <div className="sl-banner" style={{ background: "var(--surface-subtle)" }}>
          <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            <strong>Unseen / Nativised Words:</strong> {result.oov_borrowings.join(" · ")}
          </div>
        </div>
      )}

      {result?.rate_limit_notice && (
        <div className="sl-banner sl-banner-warn" role="status">
          <span>{result.rate_limit_notice}</span>
        </div>
      )}

      {errorMsg && (
        <div className="sl-banner sl-banner-error" role="alert">
          <span>{errorMsg}</span>
        </div>
      )}

      <AmbiguityDrawer
        prompts={result?.unresolved_prompts ?? []}
        existingTags={manualTags}
        isOpen={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        onApply={(newTags) => {
          setManualTags(newTags);
          setDrawerOpen(false);
          void runTranslate(newTags);
        }}
      />
    </section>
  );
};
