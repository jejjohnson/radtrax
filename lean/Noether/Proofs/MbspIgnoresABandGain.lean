import Noether
import Noether.Generated.MbspIgnoresABandGain

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: mbsp_ignores_a_band_gain_is_zero stmt-hash=c1253f22e6ae
theorem mbsp_ignores_a_band_gain_is_zero (gain : ℝ) (r110 : ℝ) (r111 : ℝ) (r120 : ℝ) (r121 : ℝ) (hyp0 : gain > (0 : ℝ)) (hyp1 : r110 > (0 : ℝ)) (hyp2 : r111 > (0 : ℝ)) (hyp3 : r120 > (0 : ℝ)) (hyp4 : r121 > (0 : ℝ)) (hdom0 : (((max r110 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom1 : (((max (gain * r120) (0 : ℝ)) + (0 : ℝ))) > 0) (hdom2 : (((((if true then (gain * r120) else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then (gain * r120) else (0 : ℝ)) * (if true then (gain * r120) else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then (gain * r121) else (0 : ℝ)))))) > 0) (hdom3 : ((((if true then (gain * r120) else (0 : ℝ)) * (if true then (gain * r120) else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then (gain * r121) else (0 : ℝ))))) ≠ 0) (hdom4 : (((max r120 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom5 : (((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ)))))) > 0) (hdom6 : ((((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) ≠ 0) :
    ((((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max (gain * r120) (0 : ℝ)) + (0 : ℝ)))) - (Real.log ((((if true then (gain * r120) else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then (gain * r120) else (0 : ℝ)) * (if true then (gain * r120) else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then (gain * r121) else (0 : ℝ))))))) - (((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max r120 (0 : ℝ)) + (0 : ℝ)))) - (Real.log ((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ)))))))) = (0 : ℝ) := by
  have hp : 0 < gain * r120 := by positivity
  simp only [max_eq_left hyp1.le, max_eq_left hyp3.le, max_eq_left hp.le, add_zero, reduceIte]
  -- the gain divides the scale factor
  have scaled : (gain * r120 * r110 + gain * r121 * r111) /
      (gain * r120 * (gain * r120) + gain * r121 * (gain * r121)) =
      (r120 * r110 + r121 * r111) / (r120 * r120 + r121 * r121) / gain := by
    field_simp
  have factor : 0 < (r120 * r110 + r121 * r111) / (r120 * r120 + r121 * r121) := by positivity
  rw [scaled, Real.log_div factor.ne' hyp0.ne', Real.log_mul hyp0.ne' hyp3.ne']
  ring

end Noether.Generated
