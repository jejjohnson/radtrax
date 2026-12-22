import Noether
import Noether.Generated.EachLayerWeighsItsPressureDrop

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: each_layer_weighs_its_pressure_drop_is_zero stmt-hash=0e37087d69c8
theorem each_layer_weighs_its_pressure_drop_is_zero (p0 : ℝ) (p1 : ℝ) (p2 : ℝ) (t0 : ℝ) (t1 : ℝ) (t2 : ℝ) (hyp0 : p0 > (0 : ℝ)) (hyp1 : p1 > (0 : ℝ)) (hyp2 : p2 > (0 : ℝ)) (hyp3 : t0 > (0 : ℝ)) (hyp4 : t1 > (0 : ℝ)) (hyp5 : t2 > (0 : ℝ)) (hyp6 : p0 > ((1.001 : ℝ) * p1)) (hyp7 : p1 > ((1.001 : ℝ) * p2)) (hdom0 : (((287.05799595894405 : ℝ) * ((0.5 : ℝ) * (t0 + t1)))) ≠ 0) (hdom1 : (p1) ≠ 0) (hdom2 : ((if (decide (((p0 - p1) / p1) < (1e-06 : ℝ))) then (1 : ℝ) else (Real.log ((1 : ℝ) + ((p0 - p1) / p1))))) ≠ 0) (hdom3 : (((1 : ℝ) + ((p0 - p1) / p1))) > 0) (hdom4 : ((2 : ℝ)) ≠ 0) (hdom5 : ((12 : ℝ)) ≠ 0) (hdom6 : ((9.80665 : ℝ)) ≠ 0) :
    (((((if (decide (((p0 - p1) / p1) < (1e-06 : ℝ))) then (p1 * (((1 : ℝ) + (((p0 - p1) / p1) / (2 : ℝ))) - ((((p0 - p1) / p1) ^ (2 : ℕ)) / (12 : ℝ)))) else ((p0 - p1) / (if (decide (((p0 - p1) / p1) < (1e-06 : ℝ))) then (1 : ℝ) else (Real.log ((1 : ℝ) + ((p0 - p1) / p1)))))) / ((287.05799595894405 : ℝ) * ((0.5 : ℝ) * (t0 + t1)))) * (9.80665 : ℝ)) * ((((287.05799595894405 : ℝ) * ((0.5 : ℝ) * (t0 + t1))) / (9.80665 : ℝ)) * (Real.log ((1 : ℝ) + ((p0 - p1) / p1))))) - (p0 - p1)) = (0 : ℝ) := by
  -- the levels are too far apart for the series
  have apart : ¬ (p0 - p1) / p1 < 1e-06 := by
    rw [not_lt, le_div_iff₀ hyp1]
    linarith
  simp only [apart, decide_false, Bool.false_eq_true, reduceIte] at hdom2 ⊢
  generalize Real.log _ = l at hdom2 ⊢
  generalize 287.05799595894405 * (0.5 * (t0 + t1)) = q at hdom0 ⊢
  field_simp
  ring

end Noether.Generated
