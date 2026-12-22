import Noether
import Noether.Generated.WhiteningCarriesTheGradient

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: whitening_carries_the_gradient_is_zero stmt-hash=b7fbf01fc7a6
theorem whitening_carries_the_gradient_is_zero (variance0 : ℝ) (variance1 : ℝ) (precision0 : ℝ) (precision1 : ℝ) (state0 : ℝ) (state1 : ℝ) (data0 : ℝ) (data1 : ℝ) (a0 : ℝ) (a1 : ℝ) (xi0 : ℝ) (xi1 : ℝ) (u0 : ℝ) (u1 : ℝ) (hyp0 : variance0 > (0 : ℝ)) (hyp1 : variance1 > (0 : ℝ)) (hdom0 : (variance0) ≥ 0) (hdom1 : (variance0) ≠ 0) (hdom2 : (variance1) ≥ 0) (hdom3 : (variance1) ≠ 0) :
    ((u0 * (((((0.5 : ℝ) * xi0) + ((0.5 : ℝ) * xi0)) + ((Real.sqrt variance0) * (((fun x => -x) a0) * (((fun x => -x) (((precision0 * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))) * (0.5 : ℝ)) + (precision0 * ((0.5 : ℝ) * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0))))))))) * (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))))) - ((Real.sqrt variance0) * ((((0.5 : ℝ) * (((Real.sqrt variance0) * xi0) / variance0)) + (((0.5 : ℝ) * ((Real.sqrt variance0) * xi0)) / variance0)) + (((fun x => -x) a0) * (((fun x => -x) (((precision0 * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))) * (0.5 : ℝ)) + (precision0 * ((0.5 : ℝ) * (data0 - (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0))))))))) * (Real.exp (((fun x => -x) a0) * (state0 + ((Real.sqrt variance0) * xi0)))))))))) + (u1 * (((((0.5 : ℝ) * xi1) + ((0.5 : ℝ) * xi1)) + ((Real.sqrt variance1) * (((fun x => -x) a1) * (((fun x => -x) (((precision1 * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1)))))) * (0.5 : ℝ)) + (precision1 * ((0.5 : ℝ) * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1))))))))) * (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1)))))))) - ((Real.sqrt variance1) * ((((0.5 : ℝ) * (((Real.sqrt variance1) * xi1) / variance1)) + (((0.5 : ℝ) * ((Real.sqrt variance1) * xi1)) / variance1)) + (((fun x => -x) a1) * (((fun x => -x) (((precision1 * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1)))))) * (0.5 : ℝ)) + (precision1 * ((0.5 : ℝ) * (data1 - (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1))))))))) * (Real.exp (((fun x => -x) a1) * (state1 + ((Real.sqrt variance1) * xi1))))))))))) = (0 : ℝ) := by
  have unit : ∀ v ξ : ℝ, 0 < v → √v * (√v * ξ / v) = ξ := by
    intro v ξ hv
    rw [mul_div_assoc', div_eq_iff hv.ne']
    linear_combination ξ * Real.mul_self_sqrt hv.le
  beta_reduce
  linear_combination -u0 * unit variance0 xi0 hyp0 - u1 * unit variance1 xi1 hyp1

end Noether.Generated
