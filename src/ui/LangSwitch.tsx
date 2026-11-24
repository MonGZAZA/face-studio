/** ไทย / EN language switch (two-segment pill). */
import { setLang, useLang } from '../i18n';

export function LangSwitch({ className = '' }: { className?: string }) {
  const lang = useLang();
  return (
    <div className={`lang-switch ${className}`} role="group" aria-label="Language / ภาษา">
      <button type="button" className={lang === 'th' ? 'is-on' : ''} aria-pressed={lang === 'th'} onClick={() => setLang('th')} lang="th">ไทย</button>
      <button type="button" className={lang === 'en' ? 'is-on' : ''} aria-pressed={lang === 'en'} onClick={() => setLang('en')} lang="en">EN</button>
    </div>
  );
}
