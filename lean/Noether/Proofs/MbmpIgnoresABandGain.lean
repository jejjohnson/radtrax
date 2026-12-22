import Noether
import Noether.Generated.MbmpIgnoresABandGain

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: mbmp_ignores_a_band_gain_is_zero stmt-hash=fc915ad32d8f
theorem mbmp_ignores_a_band_gain_is_zero (gain : ℝ) (r110 : ℝ) (r111 : ℝ) (r120 : ℝ) (r121 : ℝ) (ref110 : ℝ) (ref111 : ℝ) (ref120 : ℝ) (ref121 : ℝ) (hyp0 : gain > (0 : ℝ)) (hyp1 : r110 > (0 : ℝ)) (hyp2 : r111 > (0 : ℝ)) (hyp3 : r120 > (0 : ℝ)) (hyp4 : r121 > (0 : ℝ)) (hyp5 : ref110 > (0 : ℝ)) (hyp6 : ref111 > (0 : ℝ)) (hyp7 : ref120 > (0 : ℝ)) (hyp8 : ref121 > (0 : ℝ)) (hdom0 : (((max r110 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom1 : (((max (gain * r120) (0 : ℝ)) + (0 : ℝ))) > 0) (hdom2 : (((max ref110 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom3 : (((max ref120 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom4 : ((((((if true then (gain * r120) else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then (gain * r120) else (0 : ℝ)) * (if true then (gain * r120) else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then (gain * r121) else (0 : ℝ))))) / ((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))))) > 0) (hdom5 : (((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ)))))) ≠ 0) (hdom6 : ((((if true then (gain * r120) else (0 : ℝ)) * (if true then (gain * r120) else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then (gain * r121) else (0 : ℝ))))) ≠ 0) (hdom7 : ((((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))) ≠ 0) (hdom8 : (((max r120 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom9 : ((((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) / ((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))))) > 0) (hdom10 : ((((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) ≠ 0) :
    (((((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max (gain * r120) (0 : ℝ)) + (0 : ℝ)))) - ((Real.log ((max ref110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max ref120 (0 : ℝ)) + (0 : ℝ))))) - (Real.log (((((if true then (gain * r120) else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then (gain * r120) else (0 : ℝ)) * (if true then (gain * r120) else (0 : ℝ))) + ((if true then (gain * r121) else (0 : ℝ)) * (if true then (gain * r121) else (0 : ℝ))))) / ((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ)))))))) - ((((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max r120 (0 : ℝ)) + (0 : ℝ)))) - ((Real.log ((max ref110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max ref120 (0 : ℝ)) + (0 : ℝ))))) - (Real.log (((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) / ((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))))))) = (0 : ℝ) := by
  have hp : 0 < gain * r120 := by positivity
  simp only [max_eq_left hyp1.le, max_eq_left hyp3.le, max_eq_left hp.le, max_eq_left hyp5.le,
    max_eq_left hyp7.le, add_zero, reduceIte]
  -- the gain divides the scale factor of its pass
  have scaled : (gain * r120 * r110 + gain * r121 * r111) /
      (gain * r120 * (gain * r120) + gain * r121 * (gain * r121)) =
      (r120 * r110 + r121 * r111) / (r120 * r120 + r121 * r121) / gain := by
    field_simp
  have scene : 0 < (r120 * r110 + r121 * r111) / (r120 * r120 + r121 * r121) := by positivity
  have reference : 0 < (ref120 * ref110 + ref121 * ref111) /
      (ref120 * ref120 + ref121 * ref121) := by positivity
  rw [scaled, Real.log_div (div_pos scene hyp0).ne' reference.ne', Real.log_div scene.ne' hyp0.ne',
    Real.log_div scene.ne' reference.ne', Real.log_mul hyp0.ne' hyp3.ne']
  ring

end Noether.Generated
