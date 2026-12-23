import Noether
import Noether.Generated.MbmpChangesSignWithThePasses

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: mbmp_changes_sign_with_the_passes_is_zero stmt-hash=af4be7e045c5
theorem mbmp_changes_sign_with_the_passes_is_zero (r110 : ℝ) (r111 : ℝ) (r120 : ℝ) (r121 : ℝ) (ref110 : ℝ) (ref111 : ℝ) (ref120 : ℝ) (ref121 : ℝ) (hyp0 : r110 > (0 : ℝ)) (hyp1 : r111 > (0 : ℝ)) (hyp2 : r120 > (0 : ℝ)) (hyp3 : r121 > (0 : ℝ)) (hyp4 : ref110 > (0 : ℝ)) (hyp5 : ref111 > (0 : ℝ)) (hyp6 : ref120 > (0 : ℝ)) (hyp7 : ref121 > (0 : ℝ)) (hdom0 : (((max r110 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom1 : (((max r120 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom2 : (((max ref110 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom3 : (((max ref120 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom4 : ((((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) / ((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))))) > 0) (hdom5 : (((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ)))))) ≠ 0) (hdom6 : ((((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) ≠ 0) (hdom7 : ((((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))) ≠ 0) (hdom8 : ((((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))) / ((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))))) > 0) (hdom9 : (((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ)))))) ≠ 0) :
    (((((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max r120 (0 : ℝ)) + (0 : ℝ)))) - ((Real.log ((max ref110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max ref120 (0 : ℝ)) + (0 : ℝ))))) - (Real.log (((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))) / ((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ)))))))) + ((((Real.log ((max ref110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max ref120 (0 : ℝ)) + (0 : ℝ)))) - ((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max r120 (0 : ℝ)) + (0 : ℝ))))) - (Real.log (((((if true then ref120 else (0 : ℝ)) * (if true then ref110 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref111 else (0 : ℝ)))) / (((if true then ref120 else (0 : ℝ)) * (if true then ref120 else (0 : ℝ))) + ((if true then ref121 else (0 : ℝ)) * (if true then ref121 else (0 : ℝ))))) / ((((if true then r120 else (0 : ℝ)) * (if true then r110 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r111 else (0 : ℝ)))) / (((if true then r120 else (0 : ℝ)) * (if true then r120 else (0 : ℝ))) + ((if true then r121 else (0 : ℝ)) * (if true then r121 else (0 : ℝ))))))))) = (0 : ℝ) := by
  have flip : ∀ x y : ℝ, Real.log (x / y) = -Real.log (y / x) := by
    intro x y
    rw [← Real.log_inv, inv_div]
  simp only [reduceIte]
  rw [flip ((r120 * r110 + r121 * r111) / (r120 * r120 + r121 * r121))]
  ring

end Noether.Generated
