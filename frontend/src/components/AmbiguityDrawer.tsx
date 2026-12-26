import React, { useEffect, useMemo, useState } from "react";
import type { AmbiguityPrompt } from "../types/translate";

interface AmbiguityDrawerProps {
  prompts: AmbiguityPrompt[];
  existingTags: Record<string, string>;
  isOpen: boolean;
  onClose: () => void;
  onApply: (tags: Record<string, string>) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  definiteness: "Definiteness",
  second_person_number: "2nd-Person Number",
  clusivity: "Clusivity",
  tense_remoteness: "Tense Remoteness",
  number_precision: "Number Precision",
  case_nuance: "Case Nuance",
  mood_nuance: "Mood Nuance",
  subject_pronoun: "Subject Pronoun"
};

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

  const blockingPrompts = useMemo(
    () => prompts.filter((p) => (p.severity ?? "blocking") === "blocking"),
    [prompts]
  );
  const silentPrompts = useMemo(
    () => prompts.filter((p) => p.severity === "silent_default"),
    [prompts]
  );

  // Batch override groups: categories with >= 2 prompts sharing at least one common option_id
  const batchGroups = useMemo(() => {
    const byCat = new Map<string, AmbiguityPrompt[]>();
    for (const p of prompts) {
      const cat = p.category || "";
      if (!cat) continue;
      const arr = byCat.get(cat) ?? [];
      arr.push(p);
      byCat.set(cat, arr);
    }
    const groups: Array<{ category: string; label: string; promptIds: string[]; commonOptions: Array<{ option_id: string; label: string }> }> = [];
    for (const [cat, list] of byCat.entries()) {
      if (list.length < 2) continue;
      const firstOpts = list[0].options;
      const common = firstOpts
        .filter((opt) => list.every((p) => p.options.some((o) => o.option_id === opt.option_id)))
        .map((opt) => ({ option_id: opt.option_id, label: opt.label }));
      if (common.length > 0) {
        groups.push({
          category: cat,
          label: CATEGORY_LABELS[cat] ?? cat.replace(/_/g, " "),
          promptIds: list.map((p) => p.prompt_id),
          commonOptions: common
        });
      }
    }
    return groups;
  }, [prompts]);

  if (!isOpen || prompts.length === 0) return null;

  const renderPromptCard = (p: AmbiguityPrompt) => (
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
                    {p.severity === "silent_default" ? "Smart default" : "Recommended"}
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
  );

  const resetToDefaults = () => {
    const next: Record<string, string> = {};
    for (const p of prompts) {
      next[p.prompt_id] = p.recommended_option_id || p.options[0]?.option_id || "";
    }
    setDraft(next);
  };

  return (
    <div className="sl-modal-backdrop" role="dialog" aria-modal="true" aria-label="Resolve Linguistic Ambiguities">
      <div className="sl-modal">
        <div className="sl-modal-header">
          <strong>
            {blockingPrompts.length > 0
              ? `Review Ambiguities (${blockingPrompts.length}${silentPrompts.length > 0 ? ` + ${silentPrompts.length} defaults` : ""})`
              : `Smart Defaults (${silentPrompts.length})`}
          </strong>
          <div style={{ display: "flex", gap: "0.4rem" }}>
            <button type="button" className="sl-btn" onClick={resetToDefaults}>
              Reset to Smart Defaults
            </button>
            <button type="button" className="sl-btn" onClick={onClose}>
              Cancel
            </button>
          </div>
        </div>
        <div className="sl-modal-body">
          {batchGroups.length > 0 && (
            <div
              data-testid="batch-override-bar"
              style={{
                padding: "0.65rem 0.8rem",
                borderRadius: "8px",
                border: "1px solid var(--border)",
                background: "var(--surface-subtle)",
                display: "flex",
                flexDirection: "column",
                gap: "0.45rem"
              }}
            >
              <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>
                Batch Overrides
              </div>
              {batchGroups.map((g) => (
                <div key={g.category} style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap", fontSize: "0.82rem" }}>
                  <span style={{ fontWeight: 600 }}>{g.label} ({g.promptIds.length}):</span>
                  {g.commonOptions.map((opt) => (
                    <button
                      key={`${g.category}:${opt.option_id}`}
                      type="button"
                      className="sl-btn"
                      style={{ fontSize: "0.76rem", padding: "0.2rem 0.5rem" }}
                      onClick={() =>
                        setDraft((prev) => {
                          const next = { ...prev };
                          for (const pid of g.promptIds) {
                            next[pid] = opt.option_id;
                          }
                          return next;
                        })
                      }
                    >
                      Set all: {opt.label}
                    </button>
                  ))}
                </div>
              ))}
            </div>
          )}

          {blockingPrompts.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
              <div style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--warn-text)", textTransform: "uppercase" }}>
                Needs Review ({blockingPrompts.length})
              </div>
              {blockingPrompts.map(renderPromptCard)}
            </div>
          )}

          {silentPrompts.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
              <div style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>
                Smart Defaults (Optional) ({silentPrompts.length})
              </div>
              {silentPrompts.map(renderPromptCard)}
            </div>
          )}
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
