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
  save(look: SavedLook): Promise<void>;
  remove(id: string): Promise<void>;
}

const KEY = 'chom.looks.v1';
export const MAX_LOOKS = 12;

/** Minimal storage interface so the store is testable without a browser. */
export interface KeyValue { getItem(k: string): string | null; setItem(k: string, v: string): void }

export class LocalLooksStore implements LooksStore {
  constructor(private readonly kv: KeyValue | null = typeof localStorage !== 'undefined' ? localStorage : null) {}

  private read(): SavedLook[] {
    try {
      const raw = this.kv?.getItem(KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr : [];
    } catch {
      return [];
    }
  }

  private write(looks: SavedLook[]): void {
    // Newest first; drop the oldest when storage is full rather than failing the save.
    let list = looks.slice(0, MAX_LOOKS);
    for (;;) {
      try { this.kv?.setItem(KEY, JSON.stringify(list)); return; } catch (err) {
        if (list.length <= 1) throw err;
        list = list.slice(0, -1);
      }
    }
  }

  async list(): Promise<SavedLook[]> { return this.read(); }

  async save(look: SavedLook): Promise<void> {
    this.write([look, ...this.read().filter((l) => l.id !== look.id)]);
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
