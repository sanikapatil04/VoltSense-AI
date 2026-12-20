import { describe, expect, it } from 'vitest'
import {
  formatImputedFeatureCount,
  imputedFeaturesForDisplay,
} from './imputedFeatures'

const NINETEEN = [
  'discharge_duration_s',
  'min_temperature_c',
  'max_temperature_c',
  'mean_voltage_v',
  'min_voltage_v',
  'max_voltage_v',
  'voltage_drop_v',
  'mean_current_a',
  'voltage_drop_slope_v_per_s',
  'ica_peak_dqdv',
  'ica_valley_dqdv',
  'ica_peak_voltage_v',
  'time_to_3_8v_s',
  'time_to_3_5v_s',
  'time_to_3_2v_s',
  'time_to_3_0v_s',
  'time_to_2_7v_s',
  're_ohm',
  'rct_ohm',
]

describe('imputedFeaturesForDisplay', () => {
  it('uses SOH imputed_features when RUL is censored (empty list, quality n/a)', () => {
    const soh = { imputed_features: NINETEEN, feature_quality: 'basic' }
    const rul = { imputed_features: [], feature_quality: 'n/a' }
    const result = imputedFeaturesForDisplay(soh, rul)
    expect(result.count).toBe(NINETEEN.length)
    expect(result.names).toEqual(NINETEEN)
    expect(formatImputedFeatureCount(result.count)).toBe(String(NINETEEN.length))
  })

  it('does not treat censored RUL empty list as a count of zero', () => {
    const soh = { imputed_features: ['a', 'b'], feature_quality: 'basic' }
    const rul = { imputed_features: [], feature_quality: 'n/a' }
    expect(imputedFeaturesForDisplay(soh, rul).count).toBe(2)
    expect(imputedFeaturesForDisplay(null, rul).count).toBeNull()
    expect(formatImputedFeatureCount(imputedFeaturesForDisplay(null, rul).count)).toBe(
      'Unavailable',
    )
  })

  it('unions unique names when both SOH and RUL actually ran', () => {
    const soh = { imputed_features: ['a', 'b'], feature_quality: 'basic' }
    const rul = { imputed_features: ['b', 'c'], feature_quality: 'basic' }
    const result = imputedFeaturesForDisplay(soh, rul)
    expect(result.count).toBe(3)
    expect(result.names.sort()).toEqual(['a', 'b', 'c'])
  })

  it('returns 0 when a ran prediction genuinely imputed nothing', () => {
    const soh = { imputed_features: [], feature_quality: 'full' }
    const rul = { imputed_features: [], feature_quality: 'full' }
    expect(imputedFeaturesForDisplay(soh, rul).count).toBe(0)
    expect(formatImputedFeatureCount(0)).toBe('0')
  })

  it('returns Unavailable when imputed_features is missing', () => {
    const soh = { feature_quality: 'basic' }
    const rul = { imputed_features: [], feature_quality: 'n/a' }
    expect(imputedFeaturesForDisplay(soh, rul).count).toBeNull()
    expect(formatImputedFeatureCount(null)).toBe('Unavailable')
  })

  it('returns Unavailable when imputed_features is not an array', () => {
    const soh = { imputed_features: null, feature_quality: 'basic' }
    expect(imputedFeaturesForDisplay(soh, null).count).toBeNull()
  })

  it('B0005 and B0006 labelled responses keep RUL numerical and count ran imputations', () => {
    const soh = { imputed_features: NINETEEN, feature_quality: 'basic' }
    const rul = {
      imputed_features: NINETEEN,
      feature_quality: 'basic',
      predicted_rul_cycles: 120,
      rul_status: 'labelled',
    }
    const result = imputedFeaturesForDisplay(soh, rul)
    expect(rul.predicted_rul_cycles).not.toBeNull()
    expect(rul.rul_status).toBe('labelled')
    expect(result.count).toBe(NINETEEN.length)
    expect(formatImputedFeatureCount(result.count)).toBe(String(NINETEEN.length))
  })

  it('B0007 and B0018 censored responses keep null RUL and do not display 0', () => {
    const soh = { imputed_features: NINETEEN, feature_quality: 'basic' }
    for (const cell of ['B0007', 'B0018']) {
      const rul = {
        cell_id: cell,
        imputed_features: [] as string[],
        feature_quality: 'n/a',
        predicted_rul_cycles: null,
        rul_status: 'censored',
      }
      const result = imputedFeaturesForDisplay(soh, rul)
      expect(rul.predicted_rul_cycles).toBeNull()
      expect(rul.rul_status).toBe('censored')
      expect(result.count).toBe(NINETEEN.length)
      expect(formatImputedFeatureCount(result.count)).not.toBe('0')
    }
  })
})
