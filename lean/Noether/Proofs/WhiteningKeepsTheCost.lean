import Noether
import Noether.Generated.WhiteningKeepsTheCost

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: whitening_keeps_the_cost_is_zero stmt-hash=e78caa14eb43
theorem whitening_keeps_the_cost_is_zero (variance0 : ℝ) (variance1 : ℝ) (precision0 : ℝ) (precision1 : ℝ) (state0 : ℝ) (state1 : ℝ) (data0 : ℝ) (data1 : ℝ) (a0 : ℝ) (a1 : ℝ) (xi0 : ℝ) (xi1 : ℝ) (hyp0 : variance0 > (0 : ℝ)) (hyp1 : variance1 > (0 : ℝ)) (hdom0 : (variance0) ≥ 0) (hdom1 : (variance1) ≥ 0) (hdom2 : (variance0) ≠ 0) (hdom3 : (variance1) ≠ 0) :
    ((((0.5 : ℝ) * ((xi0 * xi0) + (xi1 * xi1))) + ((0.5 : ℝ) * (((precision0 * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))) * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))) + ((precision1 * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1)))))) * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1))))))))) - (((0.5 : ℝ) * ((((Real.sqrt variance0) * xi0) * (((Real.sqrt variance0) * xi0) / variance0)) + (((Real.sqrt variance1) * xi1) * (((Real.sqrt variance1) * xi1) / variance1)))) + ((0.5 : ℝ) * (((precision0 * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))) * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))) + ((precision1 * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1)))))) * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1)))))))))) = (0 : ℝ) := by
  -- (√v ξ)² / v = ξ²
  have unit : ∀ v ξ : ℝ, 0 < v → √v * ξ * (√v * ξ / v) = ξ * ξ := by
    intro v ξ hv
    rw [mul_div_assoc', div_eq_iff hv.ne']
    linear_combination ξ ^ 2 * Real.mul_self_sqrt hv.le
  rw [unit variance0 xi0 hyp0, unit variance1 xi1 hyp1]
  ring

end Noether.Generated
