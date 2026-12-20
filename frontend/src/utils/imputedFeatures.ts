/**
 * Display helpers for Battery Explorer imputation counts.
 *
 * Authoritative source: imputed_features on predictions that actually ran
 * the model (feature_quality !== "n/a"). Censored RUL returns an empty list
 * because the model is not invoked — that is not a real count of 0.
 */

export type ImputationSource = {
  imputed_features?: string[] | null
  feature_quality?: string | null
} | null | undefined

function isUsableSource(pred: ImputationSource): pred is {
  imputed_features: string[]
  feature_quality?: string | null
} {
  return (
    !!pred &&
    pred.feature_quality !== 'n/a' &&
    Array.isArray(pred.imputed_features)
  )
}

export function imputedFeaturesForDisplay(
  soh: ImputationSource,
  rul: ImputationSource,
): { count: number | null; names: string[] } {
  const usable = [soh, rul].filter(isUsableSource)
  if (usable.length === 0) {
    return { count: null, names: [] }
  }
  const names = Array.from(new Set(usable.flatMap(p => p.imputed_features)))
  return { count: names.length, names }
}

export function formatImputedFeatureCount(count: number | null): string {
  return count == null ? 'Unavailable' : String(count)
}
