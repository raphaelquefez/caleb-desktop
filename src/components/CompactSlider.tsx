import type { CSSProperties, ReactNode } from "react";
import { InfoTooltip } from "./InfoTooltip";

interface CompactSliderProps {
  id: string;
  label: string;
  flag?: string;
  tooltip?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  displayValue?: string;
  editable?: boolean;
  editMin?: number;
  editMax?: number;
  editStep?: number;
  ariaValueText?: string;
  headerExtra?: ReactNode;
  onChange: (next: number) => void;
}

export function CompactSlider({
  id,
  label,
  flag,
  tooltip,
  value,
  min,
  max,
  step = 1,
  disabled = false,
  displayValue,
  editable = true,
  editMin,
  editMax,
  editStep,
  ariaValueText,
  headerExtra,
  onChange,
}: CompactSliderProps) {
  const safeMax = Math.max(min, max);
  const clampedForSlider = Math.min(safeMax, Math.max(min, value));

  const sliderStyle = {
    "--attr-min": String(min),
    "--attr-max": String(safeMax),
    "--control-value": String(clampedForSlider),
  } as CSSProperties;

  const labelContent = (
    <div className="inspector-label-group">
      <label htmlFor={id} className="inspector-label">
        {label}
      </label>
      {flag && <span className="inspector-flag">{flag}</span>}
    </div>
  );

  return (
    <div className={`inspector-row slider-row ${disabled ? "is-disabled" : ""}`}>
      {tooltip ? (
        <InfoTooltip text={tooltip} className="inspector-label-wrap">
          {labelContent}
        </InfoTooltip>
      ) : (
        labelContent
      )}

      <div className="slider-controls">
        {headerExtra}

        <input
          id={id}
          type="range"
          className="compact-range"
          min={min}
          max={safeMax}
          step={step}
          disabled={disabled}
          value={clampedForSlider}
          aria-valuetext={ariaValueText ?? displayValue ?? String(value)}
          style={sliderStyle}
          onChange={(e) => {
            const parsed = Number.parseFloat(e.target.value);
            if (Number.isFinite(parsed)) {
              onChange(parsed);
            }
          }}
        />

        {editable && !disabled ? (
          <input
            type="number"
            className="slider-num"
            aria-label={`Valor numérico de ${label}`}
            min={editMin ?? min}
            max={editMax ?? safeMax}
            step={editStep ?? step}
            value={Number.isFinite(value) ? value : min}
            onChange={(e) => {
              const parsed = Number.parseFloat(e.target.value);
              if (Number.isFinite(parsed)) {
                onChange(parsed);
              }
            }}
          />
        ) : (
          <span className="slider-readout" title={displayValue ?? String(value)}>
            {displayValue ?? String(value)}
          </span>
        )}
      </div>
    </div>
  );
}
