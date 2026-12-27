/** Bottom-sheet content: feature tabs, Looks, shape sliders, skin tools. */
import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import type { ControlDef, EditParams, FeatureId, Preset, SkinParams } from '../core/types';
import { IconBrush, IconCheck, IconLeaf, IconReset, IconWand } from '../ui/icons';
import { Slider, type SliderPhase } from '../ui/Slider';
import { describeStrength, describeValue, formatAmount, valueText, wordsFor } from './descriptors';
import { getLang, tr, trDescriptor } from '../i18n';

/** Localised slider descriptor (English keeps the original wording). */
function describe(c: ControlDef, v: number): string {
  if (getLang() !== 'th') return describeValue(c, v);
  const a = Math.abs(v);
  if (a < 0.02) return tr('Natural');
  const w = wordsFor(c);
  return trDescriptor(v < 0 ? w.neg : w.pos, a);
}
const strength = (v: number) => tr(describeStrength(v));
import { FEATURE_LABEL } from './featureViews';

export type TabId = FeatureId | 'looks' | 'analysis';

export function tabLabel(t: TabId): { en: string; th: string } {
  return t === 'looks' ? { en: 'Presets', th: 'ลุค' } : t === 'analysis' ? { en: 'Analysis', th: 'วิเคราะห์' } : FEATURE_LABEL[t];
}

// ---------------------------------------------------------------------------------------

export function RefineSubnav({ tabs, active, edited, onSelect }: {
  tabs: TabId[]; active: TabId; edited: Set<TabId>; onSelect(t: TabId): void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current?.querySelector<HTMLElement>(`[data-tab="${active}"]`);
    el?.scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'smooth' });
  }, [active]);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const i = tabs.indexOf(active);
    const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
    onSelect(next);
    ref.current?.querySelector<HTMLElement>(`[data-tab="${next}"]`)?.focus();
  };

  return (
    <div className="refine-subnav" role="tablist" aria-label={tr('Features')} ref={ref} onKeyDown={onKeyDown}>
      {tabs.map((t) => {
        const l = tabLabel(t);
        const on = t === active;
        return (
          <button
            key={t}
            type="button"
            data-tab={t}
            role="tab"
            id={`tab-${t}`}
            aria-selected={on}
            aria-controls="sheet-panel"
            tabIndex={on ? 0 : -1}
            className={`tab refine-subnav__btn${on ? ' is-on' : ''}`}
            onClick={() => onSelect(t)}
            aria-label={`${getLang() === 'th' ? l.th : l.en}${edited.has(t) ? tr(', edited') : ''}`}
            title={`${l.en} · ${l.th}`}
          >
            <span className="refine-subnav__label">{getLang() === 'th' ? l.th : l.en}</span>
            {edited.has(t) && <span className="refine-subnav__dot" aria-hidden="true" />}
          </button>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------------------

export function LooksPanel({ presets, params, onPick }: { presets: Preset[]; params: EditParams; onPick(p: Preset | null): void }) {
  // Looks combine (each one only owns its features), so several can be on at once: a look is on
  // when its own sliders sit at its values. "Natural you" is on when no shape slider is edited.
  const isActive = (target: EditParams) => {
    const keys = Object.keys(target);
    return keys.length > 0 && keys.every((k) => Math.abs((target[k] ?? 0) - (params[k] ?? 0)) <= 0.02);
  };
  const naturalOn = Object.values(params).every((v) => Math.abs(v) <= 0.02);
  return (
    <div className="looks">
      <p className="dossier-kicker">{getLang() === 'th' ? 'เลือกหรือผสมลุค' : 'Preset combinations'}</p>
      <p className="panel-intro">{tr('Mix looks, tap again to remove one, then fine-tune any feature.')}</p>
      <div className="looks-grid">
        <button type="button" className={`look${naturalOn ? ' is-on' : ''}`} onClick={() => onPick(null)} aria-pressed={naturalOn}>
          <span className="look-index">00</span>
          <span className="look-meta">
            <span className="look-name">{tr('Natural you')}</span>
            <span className="look-desc">{tr('Your scan, untouched')}</span>
          </span>
          <span className="look-check" aria-hidden="true">{naturalOn ? <IconCheck size={15} /> : <IconLeaf size={14} />}</span>
        </button>
        {presets.map((p, idx) => {
          const on = isActive(p.params);
          return (
            <button key={p.id} type="button" className={`look${on ? ' is-on' : ''}`} onClick={() => onPick(p)} aria-pressed={on}>
              <span className="look-index">{String(idx + 1).padStart(2, '0')}</span>
              <span className="look-meta">
                <span className="look-name">{tr(p.label)}</span>
                <span className="look-desc">{tr(p.description)}</span>
              </span>
              <span className="look-check" aria-hidden="true">{on ? <IconCheck size={15} /> : null}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------

export function PanelHeader({ tab, canReset, onReset }: { tab: TabId; canReset: boolean; onReset(): void }) {
  const l = tabLabel(tab);
  return (
    <div className="panel-head">
      <h2 className="panel-title">{getLang() === 'th' ? l.th : l.en}</h2>
      {canReset && (
        <button type="button" className="atelier-link atelier-reset-link" onClick={onReset}>
          <IconReset size={13} /> {getLang() === 'th' ? `รีเซ็ต${l.th}` : `Reset ${l.en.toLowerCase()}`}
        </button>
      )}
    </div>
  );
}

export function ShapePanel({ controls, valueOf, flash, onChange }: {
  controls: ControlDef[];
  valueOf(id: string): number;
  flash: Record<string, number>;
  onChange(id: string, v: number, phase: SliderPhase): void;
}) {
  const essentials = controls.filter((c) => !c.advanced);
  const more = controls.filter((c) => c.advanced);
  const moreEdited = more.filter((c) => Math.abs(valueOf(c.id)) > 0.01).length;
  const [open, setOpen] = useState(false);
  // An edited advanced control is never hidden (e.g. after a Look or undo touches it).
  const showMore = open || moreEdited > 0;
  if (controls.length === 0) return <p className="panel-empty">No adjustments for this feature yet.</p>;
  const renderSlider = (c: ControlDef) => {
    const v = valueOf(c.id);
    return (
      <Slider
        key={c.id}
        id={`ctl-${c.id.replace(/[^a-z0-9_-]/gi, '-')}`}
        label={tr(c.label)}
        hint={tr(c.hint)}
        value={c.positiveOnly ? Math.max(0, v) : v}
        bipolar={!c.positiveOnly}
        softLimit={c.softLimit}
        descriptor={c.positiveOnly ? strength(Math.max(0, v)) : describe(c, v)}
        detail={c.positiveOnly ? (v >= 0.02 ? `${Math.round(v * 100)}%` : '') : formatAmount(c, v)}
        valueText={c.positiveOnly ? `${strength(Math.max(0, v))}, ${Math.round(Math.max(0, v) * 100)}%` : getLang() === 'th' ? `${describe(c, v)} ${formatAmount(c, v)}` : valueText(c, v)}
        flash={flash[c.id]}
        onChange={(nv, phase) => onChange(c.id, nv, phase)}
      />
    );
  };
  // Grouped features (the nose): every control shown under its sub-heading, in catalogue order.
  if (controls.some((c) => c.group)) {
    const groups: { name: string; items: ControlDef[] }[] = [];
    for (const c of controls) {
      const name = c.group ?? '';
      let gr = groups.find((x) => x.name === name);
      if (!gr) { gr = { name, items: [] }; groups.push(gr); }
      gr.items.push(c);
    }
    return (
      <div className="sliders">
        {groups.map((gr) => (
          <section key={gr.name} className="slider-group" aria-label={tr(gr.name)}>
            {gr.name && <h4 className="slider-group__title">{tr(gr.name)}</h4>}
            {gr.items.map(renderSlider)}
          </section>
        ))}
      </div>
    );
  }
  return (
    <div className="sliders">
      {essentials.map(renderSlider)}
      {more.length > 0 && (
        <button
          type="button"
          className={`more-toggle${showMore ? ' is-open' : ''}`}
          onClick={() => setOpen((o) => !o)}
          aria-expanded={showMore}
          disabled={moreEdited > 0 && showMore && !open}
        >
          <span>{!showMore ? tr('More options ({n})', { n: more.length }) : open ? tr('Fewer options') : tr('More options (open while edited)')}</span>
          <small>{more.map((c) => tr(c.label)).slice(0, 3).join(' · ')}{more.length > 3 ? ' …' : ''}</small>
          {moreEdited > 0 && <span className="more-badge">{tr('{n} edited', { n: moreEdited })}</span>}
        </button>
      )}
      {showMore && more.map(renderSlider)}
    </div>
  );
}

// ---------------------------------------------------------------------------------------

type SkinKey = 'clearBlemishes' | 'smooth' | 'evenTone' | 'wrinkles' | 'pigment';
const SKIN_SLIDERS: { key: SkinKey; label: string; hint: string }[] = [
  { key: 'clearBlemishes', label: 'Clear blemishes', hint: 'Removes spots and acne automatically' },
  { key: 'smooth', label: 'Smooth', hint: 'Softens texture but keeps real pores' },
  { key: 'evenTone', label: 'Even tone', hint: 'Calms redness and blotches' },
  { key: 'wrinkles', label: 'Smooth wrinkles', hint: "Softens forehead lines, frown lines and crow's feet (botox look)" },
  { key: 'pigment', label: 'Fade dark spots', hint: 'Lightens melasma, freckles and sun spots' },
];

export function SkinPanel({ skin, healMode, blemishCount, autoBusy = false, onChange, onAuto, onToggleHeal, onClearHeals }: {
  skin: SkinParams;
  healMode: boolean;
  blemishCount: number | null;
  /** Auto retouch was tapped and the skin analysis is still running. */
  autoBusy?: boolean;
  onChange(key: SkinKey, v: number, phase: SliderPhase): void;
  onAuto(): void;
  onToggleHeal(): void;
  onClearHeals(): void;
}) {
  return (
    <div className="skin">
      <div className="skin-tools">
        <button className={`tool-btn tool-auto${autoBusy ? ' is-busy' : ''}`} onClick={onAuto} disabled={autoBusy} aria-busy={autoBusy}>
          {autoBusy ? <span className="spinner" aria-hidden="true" /> : <IconWand size={20} />}
          <span>
            <strong>{autoBusy ? tr('Retouching…') : tr('Auto retouch')}</strong>
            <small aria-live="polite">{blemishCount == null ? tr('Analysing skin…') : blemishCount > 0 ? tr('{n} spots found', { n: blemishCount }) : tr('Balanced finish')}</small>
          </span>
        </button>
        <button className={`tool-btn${healMode ? ' is-on' : ''}`} onClick={onToggleHeal} aria-pressed={healMode}>
          <IconBrush size={20} />
          <span>
            <strong>{tr('Healing brush')}</strong>
            <small>{healMode ? tr('Tap spots on your face') : skin.heals.length ? tr('{n} healed', { n: skin.heals.length }) : tr('Tap to heal spots')}</small>
          </span>
        </button>
      </div>
      {skin.heals.length > 0 && (
        <div className="heal-row">
          <span>{skin.heals.length} spot{skin.heals.length === 1 ? '' : 's'} healed by hand</span>
          <button className="chip-btn" onClick={onClearHeals}>Clear</button>
        </div>
      )}
      <div className="sliders">
        {SKIN_SLIDERS.map((s) => (
          <Slider
            key={s.key}
            id={`skin-${s.key}`}
            label={tr(s.label)}
            hint={tr(s.hint)}
            value={skin[s.key] ?? 0}
            bipolar={false}
            descriptor={strength(skin[s.key] ?? 0)}
            detail={(skin[s.key] ?? 0) >= 0.02 ? `${Math.round((skin[s.key] ?? 0) * 100)}%` : ''}
            onChange={(v, phase) => onChange(s.key, v, phase)}
          />
        ))}
      </div>
    </div>
  );
}
