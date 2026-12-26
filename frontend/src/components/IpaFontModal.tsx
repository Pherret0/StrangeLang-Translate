import React, { useEffect, useState } from "react";

export type IpaUiFontChoice = "andika" | "gentium" | "system";
export type IpaReadoutFontChoice = "gentium" | "andika" | "system";

export interface IpaFontModalProps {
  open: boolean;
  onClose: () => void;
  uiFont: IpaUiFontChoice;
  readoutFont: IpaReadoutFontChoice;
  onChangeFonts: (next: { uiFont: IpaUiFontChoice; readoutFont: IpaReadoutFontChoice }) => void;
}

const PREVIEW_IPA = "t̪͡s̪  ɡ͡b  ã˥  ˧˦˧  ᵑɡ  ⁿd  ǃ  ʔ  n̩  ˈʃæ.doʊ̯";

const UI_FONT_OPTIONS: Array<{ id: IpaUiFontChoice; label: string; desc: string }> = [
  {
    id: "andika",
    label: "Andika (Recommended)",
    desc: "SIL sans-serif designed for clear phoneme pickers, IPA charts, and compact controls."
  },
  {
    id: "gentium",
    label: "Gentium",
    desc: "SIL serif with classic scholarly typography and complete diacritic stacking."
  },
  {
    id: "system",
    label: "System Default",
    desc: "Use your operating system's default sans-serif font stack."
  }
];

const READOUT_FONT_OPTIONS: Array<{ id: IpaReadoutFontChoice; label: string; desc: string }> = [
  {
    id: "gentium",
    label: "Gentium (Recommended)",
    desc: "SIL serif tuned for /IPA/ transcription readouts, tie bars, and Chao tone contours."
  },
  {
    id: "andika",
    label: "Andika",
    desc: "SIL sans-serif matching chart buttons and form inputs."
  },
  {
    id: "system",
    label: "System Default",
    desc: "Use your operating system's default sans-serif font stack."
  }
];

export const IpaFontModal: React.FC<IpaFontModalProps> = ({
  open,
  onClose,
  uiFont,
  readoutFont,
  onChangeFonts
}) => {
  const [draftUi, setDraftUi] = useState<IpaUiFontChoice>(uiFont);
  const [draftReadout, setDraftReadout] = useState<IpaReadoutFontChoice>(readoutFont);

  useEffect(() => {
    if (!open) return;
    setDraftUi(uiFont);
    setDraftReadout(readoutFont);
  }, [open, uiFont, readoutFont]);

  if (!open) return null;

  const fontStack = (choice: IpaUiFontChoice | IpaReadoutFontChoice): string => {
    if (choice === "andika") return '"SL Andika", "Andika", "Noto Sans", sans-serif';
    if (choice === "gentium") return '"SL Gentium", "Gentium Plus", "Gentium", Georgia, serif';
    return '"Segoe UI", "Noto Sans", "DejaVu Sans", system-ui, sans-serif';
  };

  return (
    <div
      className="sl-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="IPA Font Settings"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="sl-modal" style={{ maxWidth: 560 }}>
        <div className="sl-modal-header">
          <h3 style={{ margin: 0, fontSize: "1rem" }}>IPA Font Settings</h3>
          <button type="button" className="sl-btn" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="sl-modal-body" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <p style={{ margin: 0, fontSize: "0.84rem", color: "var(--text-muted)" }}>
            Choose independent bundled SIL Open Font License (OFL-1.1) fonts for IPA charts/controls and{" "}
            <span className="ipa-font">/IPA/</span> transcription readouts. These apply strictly to IPA legibility.
          </p>

          <div>
            <strong style={{ display: "block", fontSize: "0.86rem", marginBottom: "0.4rem" }}>
              IPA Charts &amp; Controls Font
            </strong>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
              {UI_FONT_OPTIONS.map((opt) => (
                <label
                  key={opt.id}
                  className={`sl-option-row ${draftUi === opt.id ? "selected" : ""}`}
                >
                  <input
                    type="radio"
                    name="ipa-ui-font"
                    value={opt.id}
                    checked={draftUi === opt.id}
                    onChange={() => setDraftUi(opt.id)}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>{opt.label}</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>{opt.desc}</div>
                  </div>
                </label>
              ))}
            </div>
            <div
              data-testid="ipa-ui-font-preview"
              style={{
                marginTop: "0.45rem",
                padding: "0.5rem 0.7rem",
                borderRadius: "6px",
                border: "1px solid var(--border)",
                background: "var(--surface-subtle)",
                fontFamily: fontStack(draftUi),
                fontSize: "1.05rem"
              }}
            >
              {PREVIEW_IPA}
            </div>
          </div>

          <div>
            <strong style={{ display: "block", fontSize: "0.86rem", marginBottom: "0.4rem" }}>
              /IPA/ Readout Font
            </strong>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
              {READOUT_FONT_OPTIONS.map((opt) => (
                <label
                  key={opt.id}
                  className={`sl-option-row ${draftReadout === opt.id ? "selected" : ""}`}
                >
                  <input
                    type="radio"
                    name="ipa-readout-font"
                    value={opt.id}
                    checked={draftReadout === opt.id}
                    onChange={() => setDraftReadout(opt.id)}
                  />
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>{opt.label}</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>{opt.desc}</div>
                  </div>
                </label>
              ))}
            </div>
            <div
              data-testid="ipa-readout-font-preview"
              style={{
                marginTop: "0.45rem",
                padding: "0.5rem 0.7rem",
                borderRadius: "6px",
                border: "1px solid var(--border)",
                background: "var(--surface-subtle)",
                fontFamily: fontStack(draftReadout),
                fontSize: "1.05rem"
              }}
            >
              /{PREVIEW_IPA}/
            </div>
          </div>
        </div>
        <div className="sl-modal-footer" style={{ justifyContent: "space-between" }}>
          <button
            type="button"
            className="sl-btn"
            onClick={() => {
              setDraftUi("andika");
              setDraftReadout("gentium");
            }}
          >
            Reset Defaults
          </button>
          <button
            type="button"
            className="sl-btn sl-btn-primary"
            onClick={() => {
              onChangeFonts({ uiFont: draftUi, readoutFont: draftReadout });
              onClose();
            }}
          >
            Save Fonts
          </button>
        </div>
      </div>
    </div>
  );
};
