"""Compact read-only SQLite index and streaming builder for full English Kaikki/Wiktionary dumps."""

from __future__ import annotations

import gzip
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Iterable


def _open_jsonl_lines(path: Path) -> Iterable[str]:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            yield from fh
    else:
        with path.open("rt", encoding="utf-8", errors="ignore") as fh:
            yield from fh


class KaikkiOfflineIndex:
    """Thread-safe read-only lookup wrapper around a compacted ``kaikki_en.sqlite`` database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def lookup_ipa(self, word: str, pos: str | None = None) -> list[str] | None:
        """Return indexed IPA segment list for *word* (preferring matching POS and RP), or None."""
        w = word.strip().lower()
        if not w:
            return None
        pos_up = (pos or "").strip().upper()
        with self._lock:
            rows = self._conn.execute(
                "SELECT pos, ipa, is_rp FROM entries WHERE word = ? AND ipa IS NOT NULL AND ipa != ''",
                (w,),
            ).fetchall()
        if not rows:
            return None
        if pos_up:
            pos_rows = [r for r in rows if r[0] == pos_up]
            if pos_rows:
                rows = pos_rows
        rows.sort(key=lambda r: (int(r[2]), 1 if r[0] != "" else 0), reverse=True)
        raw_ipa = rows[0][1]
        try:
            parsed = json.loads(raw_ipa)
            if isinstance(parsed, list) and parsed:
                return ["ɹ" if str(p) == "r" else str(p) for p in parsed]
        except json.JSONDecodeError:
            parts = raw_ipa.split()
            if parts:
                return ["ɹ" if p == "r" else p for p in parts]
        return None

    def lookup_meta(self, word: str) -> dict[str, Any] | None:
        """Return aggregated POS, ``form_of``, ``alt_of``, and synchronic morpheme metadata."""
        w = word.strip().lower()
        if not w:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT pos, form_of_json, alt_of_json, morphemes_json FROM entries WHERE word = ?",
                (w,),
            ).fetchall()
        if not rows:
            return None

        pos_tags: set[str] = set()
        form_of: dict[str, str] = {}
        alt_of: list[str] = []
        morphemes: list[dict[str, Any]] = []
        seen_morphs: set[tuple[str, tuple[str, ...]]] = set()

        for r_pos, fo_raw, ao_raw, m_raw in rows:
            if r_pos:
                pos_tags.add(str(r_pos))
            if fo_raw:
                try:
                    fo_val = json.loads(fo_raw)
                    if isinstance(fo_val, str) and r_pos and r_pos not in form_of:
                        form_of[r_pos] = fo_val
                except json.JSONDecodeError:
                    pass
            if ao_raw:
                try:
                    for item in json.loads(ao_raw) or []:
                        if isinstance(item, str) and item not in alt_of:
                            alt_of.append(item)
                except json.JSONDecodeError:
                    pass
            if m_raw:
                try:
                    for m_item in json.loads(m_raw) or []:
                        if isinstance(m_item, dict):
                            kind = str(m_item.get("kind", ""))
                            parts = tuple(str(p) for p in (m_item.get("parts") or []))
                            sig = (kind, parts)
                            if kind and parts and sig not in seen_morphs:
                                seen_morphs.add(sig)
                                morphemes.append({"kind": kind, "parts": list(parts)})
                except json.JSONDecodeError:
                    pass

        return {
            "pos": sorted(pos_tags),
            "form_of": form_of,
            "alt_of": alt_of,
            "morphemes": morphemes[:4],
        }


def build_kaikki_sqlite_index(
    input_path: Path,
    output_db: Path,
    batch_size: int = 5000,
    progress_callback: Callable[[int, int], None] | None = None,
    progress_interval: int = 100_000,
) -> dict[str, int]:
    """Stream an English Kaikki ``.jsonl`` or ``.jsonl.gz`` dump into a compact SQLite index."""
    from strangelang_translate.runtime.lexicon_cache import (
        _WIKT_POS_TO_UPOS,
        extract_wiktionary_lexical_meta,
        extract_wiktionary_rp_ipa,
    )

    in_path = Path(input_path)
    out_path = Path(output_db)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute(
        """
        CREATE TABLE entries (
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            ipa TEXT,
            is_rp INTEGER NOT NULL DEFAULT 0,
            form_of_json TEXT,
            alt_of_json TEXT,
            morphemes_json TEXT,
            PRIMARY KEY (word, pos)
        )
        """
    )

    lines_read = 0
    rows_written = 0
    ipa_entries = 0
    meta_entries = 0
    pending: dict[tuple[str, str], tuple[str | None, int, str | None, list[str], list[dict[str, Any]]]] = {}

    def _flush() -> None:
        nonlocal rows_written, ipa_entries, meta_entries
        if not pending:
            return
        rows = []
        for (w, upos), (ipa_json, is_rp, fo_json, alt_list, morph_list) in pending.items():
            if ipa_json:
                ipa_entries += 1
            if fo_json or alt_list or morph_list:
                meta_entries += 1
            rows.append(
                (
                    w,
                    upos,
                    ipa_json,
                    is_rp,
                    fo_json,
                    json.dumps(alt_list, ensure_ascii=False) if alt_list else None,
                    json.dumps(morph_list, ensure_ascii=False) if morph_list else None,
                )
            )
        conn.executemany(
            """
            INSERT INTO entries (word, pos, ipa, is_rp, form_of_json, alt_of_json, morphemes_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(word, pos) DO UPDATE SET
                ipa = CASE
                    WHEN excluded.is_rp > entries.is_rp OR entries.ipa IS NULL THEN excluded.ipa
                    ELSE entries.ipa
                END,
                is_rp = MAX(entries.is_rp, excluded.is_rp),
                form_of_json = COALESCE(entries.form_of_json, excluded.form_of_json),
                alt_of_json = COALESCE(entries.alt_of_json, excluded.alt_of_json),
                morphemes_json = COALESCE(entries.morphemes_json, excluded.morphemes_json)
            """,
            rows,
        )
        rows_written += len(rows)
        pending.clear()

    try:
        for raw_line in _open_jsonl_lines(in_path):
            s = raw_line.strip()
            if not s:
                continue
            lines_read += 1
            if (
                progress_callback is not None
                and progress_interval > 0
                and lines_read % progress_interval == 0
            ):
                progress_callback(lines_read, rows_written + len(pending))
            try:
                entry = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue

            lang_code = str(entry.get("lang_code", "")).strip().lower()
            lang_name = str(entry.get("lang", "")).strip().lower()
            if lang_code and lang_code != "en":
                continue
            if not lang_code and lang_name and lang_name != "english":
                continue

            word = str(entry.get("word", "")).strip().lower()
            if not word or any(ch.isspace() for ch in word):
                continue

            wikt_pos = str(entry.get("pos", "")).strip().lower()
            upos = _WIKT_POS_TO_UPOS.get(wikt_pos, "")

            ipa_tokens = extract_wiktionary_rp_ipa(entry, pos=upos or None)
            has_rp = 0
            for sound in entry.get("sounds") or []:
                if isinstance(sound, dict):
                    tags = {str(t).strip().lower() for t in (sound.get("tags") or [])}
                    if "received-pronunciation" in tags or "rp" in tags or "uk" in tags or "british" in tags:
                        has_rp = 1
                        break

            meta = extract_wiktionary_lexical_meta(entry)
            fo_target = (meta.get("form_of") or {}).get(upos) if upos else None
            alt_list = list(meta.get("alt_of") or [])
            morph_list = list(meta.get("morphemes") or [])

            if not ipa_tokens and not fo_target and not alt_list and not morph_list:
                continue

            ipa_json = json.dumps(ipa_tokens, ensure_ascii=False) if ipa_tokens else None
            fo_json = json.dumps(fo_target, ensure_ascii=False) if fo_target else None

            key = (word, upos)
            existing = pending.get(key)
            if existing is None:
                pending[key] = (ipa_json, has_rp, fo_json, alt_list, morph_list)
            else:
                e_ipa, e_rp, e_fo, e_alt, e_morph = existing
                chosen_ipa = ipa_json if (ipa_json and (has_rp > e_rp or e_ipa is None)) else e_ipa
                chosen_rp = max(e_rp, has_rp)
                chosen_fo = e_fo or fo_json
                merged_alt = list(dict.fromkeys(e_alt + alt_list))
                merged_morph = (e_morph + morph_list)[:4]
                pending[key] = (chosen_ipa, chosen_rp, chosen_fo, merged_alt, merged_morph)

            if len(pending) >= batch_size:
                _flush()

        _flush()
        conn.execute("CREATE INDEX idx_entries_word ON entries(word)")
        conn.commit()
        conn.execute("VACUUM")
        conn.execute("ANALYZE")
        conn.close()
        if out_path.exists():
            out_path.unlink()
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "lines_read": lines_read,
        "entries_written": rows_written,
        "ipa_entries": ipa_entries,
        "meta_entries": meta_entries,
    }
