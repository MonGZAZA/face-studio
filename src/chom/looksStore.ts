/**
 * Saved looks.
 *
 * `LooksStore` is the seam for the CHOM backend. Today only `LocalLooksStore` exists: looks stay on
 * this device (localStorage), with a small JPEG thumbnail of the rendered result. No face photo,
 * mesh or landmark data is stored, only slider values. A future Supabase store maps a look onto
 * `ai_simulations` (params as JSON, thumbnail in a private storage bucket) once consent and the
 * database security migration are in place; see README "CHOM integration".
 */
import type { EditParams, SkinParams } from '../core/types';

export interface SavedLook {
  id: string;
  name: string;
  createdAt: string;
  params: EditParams;
  skin: Omit<SkinParams, 'heals'> & { healCount: number };
  naturalness: number;
  /** data:image/jpeg URL, ~256 px wide. */
  thumbnail: string;
  source: 'scan' | 'photo' | 'sample';
}

export interface LooksStore {
  list(): Promise<SavedLook[]>;
  /** Resolves with how many older looks had to be dropped to make room (0 normally). */
  save(look: SavedLook): Promise<number | void>;
  remove(id: string): Promise<void>;
}

const KEY = 'chom.looks.v1';
export const MAX_LOOKS = 12;

/** Minimal storage interface so the store is testable without a browser. */
export interface KeyValue { getItem(k: string): string | null; setItem(k: string, v: string): void }

/** `localStorage`, or null when the browser blocks it (reading the property itself can throw, `typeof` does not guard that). */
function defaultStorage(): KeyValue | null {
  try { return typeof localStorage !== 'undefined' ? localStorage : null; } catch { return null; }
}

export class LocalLooksStore implements LooksStore {
  constructor(private readonly kv: KeyValue | null = defaultStorage()) {}

  private read(): SavedLook[] {
    try {
      const raw = this.kv?.getItem(KEY);
      const arr = raw ? JSON.parse(raw) : [];
      // Drop anything malformed (a hand-edited or older entry) so one bad record cannot break saving every later look.
      return Array.isArray(arr) ? arr.filter((x): x is SavedLook => !!x && typeof x.id === 'string' && typeof x.thumbnail === 'string') : [];
    } catch {
      return [];
    }
  }

  /** Returns how many of `looks` were NOT stored (over the cap, or dropped because storage was full). */
  private write(looks: SavedLook[]): number {
    // Newest first; drop the oldest when storage is full rather than failing the save.
    let list = looks.slice(0, MAX_LOOKS);
    for (;;) {
      try { this.kv?.setItem(KEY, JSON.stringify(list)); return looks.length - list.length; } catch (err) {
        if (list.length <= 1) throw err;
        list = list.slice(0, -1);
      }
    }
  }

  async list(): Promise<SavedLook[]> { return this.read(); }

  async save(look: SavedLook): Promise<number> {
    return this.write([look, ...this.read().filter((l) => l.id !== look.id)]);
  }

  async remove(id: string): Promise<void> {
    this.write(this.read().filter((l) => l.id !== id));
  }
}

/** Downscales a PNG/JPEG blob to a small JPEG data URL for the look card. Browser only. */
export async function makeThumbnail(blob: Blob, width = 256): Promise<string> {
  const bmp = await createImageBitmap(blob);
  const h = Math.round((bmp.height / bmp.width) * width);
  const c = document.createElement('canvas');
  c.width = width; c.height = h;
  c.getContext('2d')!.drawImage(bmp, 0, 0, width, h);
  bmp.close();
  return c.toDataURL('image/jpeg', 0.78);
}

export function newLookId(): string {
  return `look-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`;
}
