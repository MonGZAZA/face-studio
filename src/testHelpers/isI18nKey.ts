/** True when `s` is a KEY of the Thai table in i18n.ts (quoted either way, or a bare identifier key like `Hair:`), not just a substring of some other entry. */
export function isI18nKey(i18n: string, s: string): boolean {
  const variants = [s, s.replace(/'/g, "\'"), s.replace(/"/g, '\\"')];
  if (variants.some((v) => i18n.includes(`'${v}':`) || i18n.includes(`"${v}":`))) return true;
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(s)) return false;
  for (let at = i18n.indexOf(`${s}:`); at >= 0; at = i18n.indexOf(`${s}:`, at + 1)) {
    const before = at === 0 ? ' ' : i18n[at - 1];
    if (before === ' ' || before === ',' || before === '{' || before === '\n' || before === '\t') return true; // a bare key, not the tail of another word
  }
  return false;
}
