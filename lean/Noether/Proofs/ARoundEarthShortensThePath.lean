import Noether
import Noether.Generated.ARoundEarthShortensThePath

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: a_round_earth_shortens_the_path_never_positive stmt-hash=2434eebebb6b
theorem a_round_earth_shortens_the_path_never_positive (mu0 : ℝ) (mu : ℝ) (z : ℝ) (dz : ℝ) (radius : ℝ) (hyp0 : dz > (0 : ℝ)) (hyp1 : radius > (0 : ℝ)) (hyp2 : mu0 > (0 : ℝ)) (hyp3 : mu0 ≤ (1 : ℝ)) (hyp4 : mu > (0 : ℝ)) (hyp5 : mu ≤ (1 : ℝ)) (hyp6 : z > (dz / (2 : ℝ))) (hdom0 : ((2 : ℝ)) ≠ 0) (hdom1 : (((if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ))))))))) + (if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ))))))))))) ≠ 0) (hdom2 : ((if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))))) ≥ 0) (hdom3 : ((if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))))) ≥ 0) (hdom4 : (((if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ))))))))) + (if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ))))))))))) ≠ 0) (hdom5 : ((if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))))) ≥ 0) (hdom6 : ((if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))))) ≥ 0) (hdom7 : (mu0) ≠ 0) (hdom8 : (mu) ≠ 0) :
    (((if (decide (mu0 ≥ (0 : ℝ))) then (((((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))) + (z - (dz / (2 : ℝ)))) / ((if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ))))))))) + (if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu0 ≥ (0 : ℝ))) then mu0 else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ))))))))))) else Noether.nan) + (if (decide (mu ≥ (0 : ℝ))) then (((((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))) + (z - (dz / (2 : ℝ)))) / ((if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z + (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z + (dz / (2 : ℝ))))))))) + (if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ)))))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (mu ≥ (0 : ℝ))) then mu else (1 : ℝ))) ^ (2 : ℕ)) + ((z - (dz / (2 : ℝ))) * (((2 : ℝ) * radius) + (z - (dz / (2 : ℝ))))))))))) else Noether.nan)) - (((1 : ℝ) / mu0) + ((1 : ℝ) / mu))) ≤ (0 : ℝ) := by
  have hb : 0 < z - dz / 2 := by linarith
  have ht : 0 < z + dz / 2 := by linarith
  -- (R + h) c ≤ √((R c)² + h (2R + h)), because c ≤ 1
  have root : ∀ c h : ℝ, 0 < c → c ≤ 1 → 0 < h →
      (radius + h) * c ≤ √((radius * c) ^ 2 + h * (2 * radius + h)) := by
    intro c h hc hc1 hh
    apply Real.le_sqrt_of_sq_le
    have : 0 ≤ h * (2 * radius + h) * (1 - c ^ 2) := by
      apply mul_nonneg (by positivity)
      nlinarith
    nlinarith
  have flat : ∀ c : ℝ, 0 < c → c ≤ 1 →
      (2 * radius + (z + dz / 2) + (z - dz / 2)) /
        (√((radius * c) ^ 2 + (z + dz / 2) * (2 * radius + (z + dz / 2))) +
          √((radius * c) ^ 2 + (z - dz / 2) * (2 * radius + (z - dz / 2)))) ≤ 1 / c := by
    intro c hc hc1
    have h1 := root c _ hc hc1 ht
    have h2 := root c _ hc hc1 hb
    have : 0 < (radius + (z + dz / 2)) * c := by positivity
    have : 0 < (radius + (z - dz / 2)) * c := by positivity
    rw [div_le_div_iff₀ (by linarith) hc]
    linarith
  have above : ∀ c h : ℝ, 0 < c → 0 < h → ¬ (radius * c) ^ 2 + h * (2 * radius + h) ≤ 0 := by
    intro c h hc hh
    exact not_le.mpr (by positivity)
  simp only [ge_iff_le, hyp2.le, hyp4.le, decide_true, reduceIte, above _ _ hyp2 ht,
    above _ _ hyp2 hb, above _ _ hyp4 ht, above _ _ hyp4 hb, decide_false, Bool.false_eq_true]
  linarith [flat mu0 hyp2 hyp3, flat mu hyp4 hyp5]

end Noether.Generated
