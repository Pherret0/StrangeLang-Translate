export interface CachedLocalPack {
  packId: string;
  filename: string;
  familyName: string;
  data: ArrayBuffer;
  savedAt: number;
}

const DB_NAME = "strangelang_translator_packs";
const STORE_NAME = "ephemeral_packs";
const DB_VERSION = 1;

function openDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "packId" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
  });
}

export async function saveLocalPackBlob(record: CachedLocalPack): Promise<void> {
  const db = await openDb();
  if (!db) return;
  return new Promise((resolve) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(record);
    tx.oncomplete = () => resolve();
    tx.onerror = () => resolve();
  });
}

export async function getLocalPackBlob(packId: string): Promise<CachedLocalPack | null> {
  const db = await openDb();
  if (!db) return null;
  return new Promise((resolve) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).get(packId);
    req.onsuccess = () => resolve((req.result as CachedLocalPack | undefined) ?? null);
    req.onerror = () => resolve(null);
  });
}

export async function deleteLocalPackBlob(packId: string): Promise<void> {
  const db = await openDb();
  if (!db) return;
  return new Promise((resolve) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).delete(packId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => resolve();
  });
}

export async function listLocalPackBlobs(): Promise<CachedLocalPack[]> {
  const db = await openDb();
  if (!db) return [];
  return new Promise((resolve) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => resolve((req.result as CachedLocalPack[] | undefined) ?? []);
    req.onerror = () => resolve([]);
  });
}
