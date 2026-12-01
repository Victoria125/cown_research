-- Só o necessário: números reais (com sSup), somas finitas e a tática field_simp.
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp

/-!
# Exposições proporcionais dão um perfil plano em μ

Nos arquivos de exposição de 2024, a exposição semanal de um μ é quase exatamente um múltiplo
da de outro μ (verify/flat_profile.py: correlação 1,000; a de μ = 0,196 é cerca de 50 vezes a
de μ = 0,007 em toda vaca-semana). Aqui se prova que, se a exposição for exatamente k vezes
outra (k > 0), o modelo alcança exatamente os mesmos log-likelihoods, porque o β absorve a
escala. Então o melhor ajuste, que é o ponto do perfil, é o mesmo para os dois μ, e o perfil
não consegue escolher entre eles.

O resultado vale para qualquer log-likelihood que dependa da exposição só pelo risco da semana
h = 7·λ0 + β·E. Isso inclui o modelo do projeto (src/glm.py), em que a semana contribui
c·log(1 − e^(−h)) − (n − c)·h, com c casos entre n unidades em risco (por vaca ou por pata).
As semanas são um conjunto finito `s` qualquer.

`lake build FlatProfile` confere as provas.
-/

namespace FlatProfile

variable {ι : Type*}

/-- Log-likelihood de todas as semanas `s`: soma de uma função `g` do risco da semana
h = 7·λ0 + β·E, dos casos `c` e das unidades em risco `n`. -/
def logLik (s : Finset ι) (g : ℝ → ℝ → ℝ → ℝ) (lam0 β : ℝ) (E c n : ι → ℝ) : ℝ :=
  ∑ i ∈ s, g (lam0 * 7 + β * E i) (c i) (n i)

/-- Multiplicar a exposição por k é o mesmo que multiplicar β por k. -/
theorem logLik_scale (s : Finset ι) (g : ℝ → ℝ → ℝ → ℝ) (lam0 β k : ℝ) (E c n : ι → ℝ) :
    logLik s g lam0 β (fun i => k * E i) c n = logLik s g lam0 (β * k) E c n := by
  simp only [logLik, mul_assoc]

/-- Os log-likelihoods que o modelo alcança com λ0 ≥ 0 e β ≥ 0. -/
def achievable (s : Finset ι) (g : ℝ → ℝ → ℝ → ℝ) (E c n : ι → ℝ) : Set ℝ :=
  {v | ∃ lam0 β, 0 ≤ lam0 ∧ 0 ≤ β ∧ logLik s g lam0 β E c n = v}

/-- Com a exposição k·E (k > 0), o modelo alcança exatamente os mesmos valores que com E:
cada (λ0, β) com E corresponde a (λ0, β/k) com k·E, e vice-versa. -/
theorem achievable_scale (s : Finset ι) (g : ℝ → ℝ → ℝ → ℝ) {k : ℝ} (hk : 0 < k)
    (E c n : ι → ℝ) :
    achievable s g (fun i => k * E i) c n = achievable s g E c n := by
  ext v
  constructor
  · rintro ⟨lam0, β, h0, hβ, rfl⟩
    exact ⟨lam0, β * k, h0, mul_nonneg hβ hk.le, (logLik_scale s g lam0 β k E c n).symm⟩
  · rintro ⟨lam0, β, h0, hβ, rfl⟩
    refine ⟨lam0, β / k, h0, div_nonneg hβ hk.le, ?_⟩
    have hb : β / k * k = β := by field_simp
    rw [logLik_scale, hb]

/-- O ponto do perfil (o melhor log-likelihood) é igual com E e com k·E: exposições
proporcionais dão um perfil plano. -/
theorem profile_flat (s : Finset ι) (g : ℝ → ℝ → ℝ → ℝ) {k : ℝ} (hk : 0 < k)
    (E c n : ι → ℝ) :
    sSup (achievable s g (fun i => k * E i) c n) = sSup (achievable s g E c n) := by
  rw [achievable_scale s g hk]

/-- O β do melhor ajuste é dividido por k: (λ0, β) com E e (λ0, β/k) com k·E dão o mesmo
log-likelihood. Nos dados, β = 1,779·10⁻⁴ com μ = 0,007 e 3,558·10⁻⁶ com a exposição × 50. -/
theorem best_beta_divided_by_k (s : Finset ι) (g : ℝ → ℝ → ℝ → ℝ) {k : ℝ} (hk : 0 < k)
    (lam0 β : ℝ) (E c n : ι → ℝ) :
    logLik s g lam0 (β / k) (fun i => k * E i) c n = logLik s g lam0 β E c n := by
  have hb : β / k * k = β := by field_simp
  rw [logLik_scale, hb]

/-- O contrário também importa: sem proporcionalidade, o modelo pode dar valores diferentes.
Duas semanas (0 e 1), uma com caso e outra sem: com as exposições (1, 1) e (1, 2), que não
são múltiplas uma da outra, e a função do modelo do projeto trocada por uma mais simples,
h ↦ −h, os log-likelihoods com o mesmo (λ0, β) = (0, 1) já diferem (−2 e −3). -/
theorem not_proportional_can_differ :
    logLik ({0, 1} : Finset ℕ) (fun h _ _ => -h) 0 1 (fun _ => 1)
        (fun i => if i = 0 then 1 else 0) (fun _ => 1) ≠
      logLik ({0, 1} : Finset ℕ) (fun h _ _ => -h) 0 1 (fun i => if i = 0 then 1 else 2)
        (fun i => if i = 0 then 1 else 0) (fun _ => 1) := by
  rw [logLik, logLik, Finset.sum_pair (by norm_num), Finset.sum_pair (by norm_num)]
  norm_num

end FlatProfile
