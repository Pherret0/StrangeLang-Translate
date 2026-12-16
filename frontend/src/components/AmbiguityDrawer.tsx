import React, { useEffect, useState } from "react";
import type { AmbiguityPrompt } from "../types/translator";

interface AmbiguityDrawerProps {
  prompts: AmbiguityPrompt[];
  existingTags: Record<string, string>;
  isOpen: boolean;
  onClose: () => void;
  onApply: (tags: Record<string, string>) => void;
}

function renderHighlightedContext(context: string, span: string): React.ReactNode {
  if (!context || !span) return context;
  const idx = context.toLowerCase().indexOf(span.toLowerCase());
  if (idx === -1) return context;
  return (
    <>
      {context.slice(0, idx)}
      <mark className="sl-context-mark">{context.slice(idx, idx + span.length)}</mark>
      {context.slice(idx + span.length)}
    </>
  );
}

export const AmbiguityDrawer: React.FC<AmbiguityDrawerProps> = ({
  prompts,
  existingTags,
  isOpen,
  onClose,
  onApply
}) => {
  const [draft, setDraft] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!isOpen) return;
    const init: Record<string, string> = { ...existingTags };
    for (const p of prompts) {
      if (!init[p.prompt_id]) {
        init[p.prompt_id] = p.recommended_option_id || p.options[0]?.option_id || "";
      }
    }
    setDraft(init);
  }, [isOpen, prompts, existingTags]);

  if (!isOpen || prompts.length === 0) return null;

  return (
    <div className="sl-modal-backdrop" role="dialog" aria-modal="true" aria-label="Resolve Linguistic Ambiguities">
      <div className="sl-modal">
        <div className="sl-modal-header">
          <strong>Review Ambiguities ({prompts.length})</strong>
          <button type="button" className="sl-btn" onClick={onClose}>
            Cancel
          </button>
        </div>
        <div className="sl-modal-body">
          {prompts.map((p) => (
            <div key={p.prompt_id} className="sl-prompt-card">
              <div className="sl-context-box">
                <span style={{ color: "var(--text-faint)", marginRight: "0.4rem" }}>Context:</span>
                {renderHighlightedContext(p.context_sentence, p.source_span)}
              </div>
              <div style={{ fontWeight: 600, fontSize: "0.94rem" }}>{p.question}</div>
              {p.options.map((opt) => {
                const selected = draft[p.prompt_id] === opt.option_id;
                const isRec = opt.option_id === p.recommended_option_id;
                const showConf = p.kind !== "information_asymmetry";
                return (
                  <label
                    key={opt.option_id}
                    className={`sl-option-row ${selected ? "selected" : ""}`}
                  >
                    <input
                      type="radio"
                      name={p.prompt_id}
                      value={opt.option_id}
                      checked={selected}
                      onChange={() =>
                        setDraft((prev) => ({ ...prev, [p.prompt_id]: opt.option_id }))
                      }
                    />
                    <div style={{ flex: 1 }}>
                      <div style={{ fontWeight: 600, fontSize: "0.9rem" }}>
                        {opt.label}
                        {showConf ? ` (${Math.round(opt.confidence * 100)}%)` : ""}
                        {isRec ? (
                          <span
                            style={{
                              marginLeft: "0.45rem",
                              fontSize: "0.75rem",
                              color: "var(--accent)"
                            }}
                          >
                            Recommended
                          </span>
                        ) : null}
                      </div>
                      <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                        {opt.detail}
                      </div>
                    </div>
                  </label>
                );
              })}
            </div>
          ))}
        </div>
        <div className="sl-modal-footer">
          <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            Selections lock this translation cleanly without mutating the pack.
          </span>
          <button
            type="button"
            className="sl-btn sl-btn-primary"
            onClick={() => onApply(draft)}
          >
            Apply &amp; Translate
          </button>
        </div>
      </div>
    </div>
  );
};
