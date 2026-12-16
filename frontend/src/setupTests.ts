import "@testing-library/jest-dom";

const _memStore: Record<string, string> = {};
const storageMock: Storage = {
  get length() {
    return Object.keys(_memStore).length;
  },
  clear() {
    for (const k of Object.keys(_memStore)) delete _memStore[k];
  },
  getItem(key: string) {
    return Object.prototype.hasOwnProperty.call(_memStore, key) ? _memStore[key] : null;
  },
  key(index: number) {
    return Object.keys(_memStore)[index] ?? null;
  },
  removeItem(key: string) {
    delete _memStore[key];
  },
  setItem(key: string, value: string) {
    _memStore[key] = String(value);
  }
};

Object.defineProperty(window, "localStorage", {
  value: storageMock,
  writable: true,
  configurable: true
});
