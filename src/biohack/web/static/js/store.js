// The user's workspace, kept in this browser (IndexedDB). Figures and their
// results never leave the device except to be read by the API, which keeps
// nothing. If storage is unavailable (private mode), the workspace simply
// lasts until the tab closes.

const DB = "peaklift";
const STORE = "figures";
let dbPromise = null;

function open() {
  if (!("indexedDB" in globalThis)) return Promise.resolve(null);
  dbPromise ??= new Promise((resolve) => {
    // Some browsers never answer (locked profiles, some private modes):
    // carry on without saving rather than wait forever.
    setTimeout(() => resolve(null), 1500);
    const request = indexedDB.open(DB, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve(null);
    request.onblocked = () => resolve(null);
  });
  return dbPromise;
}

async function run(mode, action) {
  const db = await open();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE, mode);
      const request = action(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(request?.result ?? null);
      tx.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export const store = {
  all: () => run("readonly", (s) => s.getAll()).then((rows) => (rows || []).sort((a, b) => a.addedAt - b.addedAt)),
  put: (figure) => run("readwrite", (s) => s.put(serialisable(figure))),
  remove: (id) => run("readwrite", (s) => s.delete(id)),
  clear: () => run("readwrite", (s) => s.clear()),
};

// Object URLs and in-flight state don't belong on disk.
function serialisable(figure) {
  const { url, ...rest } = figure;
  if (rest.status === "reading" || rest.status === "queued") rest.status = "queued";
  return rest;
}
