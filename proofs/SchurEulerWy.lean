/-!
Formal algebraic and resource-geometry certificates for the 3-Stage Decoupled
Parallel Schur-Euler WY Gated DeltaProduct (GDP) Vulkan cooperative-matrix
prefill kernel (`gated_delta_product_wy.comp`), cross-pollinated from
`justrach/nanoattention` PR #44 (`proofs/TreeWyProofs.lean`).

Proves:
1. General nilpotent Euler-Neumann exact inversion (`L^{2^k} = 0 -> (1+L)*prod = 1`)
   over any associative unital ring, plus concrete corollaries for 4x4 leaves
   (`leaf4_wy_exact`), degree-2 Schur merges (`schur_merge_nilpotent2_exact`),
   depth-7 speculative trees (`tree_wy_depth7_exact`), `M = 24 <= 32` (`chunk_wy_m32_exact`),
   and `M = 48 <= 64` (`chunk_wy_m64_exact`).
2. Hierarchical `2x2` (`4 -> 8`) and `3x3` (`8 -> 24`, `16 -> 48`) parallel block
   Schur-Euler inversion exactness (`block2x2_schur_euler_exact`,
   `block3x3_schur_euler_exact`), covering all right- and left-inverse off-diagonal
   block equations without unstable flat high-order matrix powers.
3. Concrete `IntMat n` ring instance + strict lower-triangular and depth-`D`
   tree-ancestor nilpotency (`strict_lower_euler_exact`, `tree_ancestor_euler_exact`).
4. Exact geometry, TG shared-memory bounds (`<= 32 KiB` Stage 1, `<= 16 KiB` Stage 2
   for 2+ TG/core occupancy), and 64-byte workspace section alignments for both
   `DK = 128` (NemoChonk) and `DK = 64` (Dory 2.0) builds (`omarchy_gdp_euler_wy_bounds`).

Lean 4 core only: zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
namespace SchurEulerWy

/-! ### 1. Abstract Associative Unital Ring & Nilpotent Euler-Neumann Identity -/

class WyRing (α : Type u) where
  zero : α
  one : α
  add : α → α → α
  neg : α → α
  mul : α → α → α
  add_assoc : ∀ a b c : α, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : α, add a b = add b a
  zero_add : ∀ a : α, add zero a = a
  add_neg : ∀ a : α, add a (neg a) = zero
  mul_assoc : ∀ a b c : α, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : α, mul one a = a
  mul_one : ∀ a : α, mul a one = a
  left_distrib : ∀ a b c : α, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c : α, mul (add a b) c = add (mul a c) (mul b c)

namespace WyRing

variable {α : Type u} [WyRing α]

def sub (a b : α) : α := add a (neg b)

theorem add_zero (a : α) : add a zero = a := by
  rw [add_comm, zero_add]

theorem neg_add (a : α) : add (neg a) a = zero := by
  rw [add_comm, add_neg]

theorem add_left_cancel {a b c : α} (h : add a b = add a c) : b = c := by
  have h1 : add (neg a) (add a b) = add (neg a) (add a c) := congrArg (add (neg a)) h
  rw [← add_assoc, ← add_assoc, neg_add, zero_add, zero_add] at h1
  exact h1

theorem mul_zero (a : α) : mul a zero = zero := by
  have h : add (mul a zero) (mul a zero) = add (mul a zero) zero := by
    rw [← left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : α) : mul zero a = zero := by
  have h : add (mul zero a) (mul zero a) = add (mul zero a) zero := by
    rw [← right_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem neg_eq_of_add_eq_zero {a b : α} (h : add a b = zero) : neg a = b := by
  have h1 : add a (neg a) = add a b := by rw [add_neg, h]
  exact add_left_cancel h1

theorem mul_neg (a b : α) : mul a (neg b) = neg (mul a b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_neg, mul_zero]

theorem neg_mul (a b : α) : mul (neg a) b = neg (mul a b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← right_distrib, add_neg, zero_mul]

theorem neg_zero : neg (zero : α) = zero := by
  apply neg_eq_of_add_eq_zero
  exact add_zero zero

theorem neg_neg (a : α) : neg (neg a) = a := by
  apply neg_eq_of_add_eq_zero
  exact neg_add a

theorem sub_zero (a : α) : sub a zero = a := by
  unfold sub
  rw [neg_zero, add_zero]

theorem one_add_mul_one_sub (x : α) :
    mul (add one x) (sub one x) = sub one (mul x x) := by
  unfold sub
  rw [left_distrib, right_distrib, right_distrib]
  rw [one_mul, mul_one, mul_neg, mul_neg, one_mul]
  rw [add_assoc, ← add_assoc x (neg x), add_neg, zero_add]

theorem one_sub_mul_one_add (x : α) :
    mul (sub one x) (add one x) = sub one (mul x x) := by
  unfold sub
  rw [left_distrib, right_distrib, right_distrib]
  rw [one_mul, mul_one, neg_mul, one_mul]
  rw [add_assoc, ← add_assoc (neg x) x, neg_add, zero_add]

def ringPow (x : α) : Nat → α
  | 0 => one
  | n + 1 => mul (ringPow x n) x

theorem ringPow_zero (x : α) : ringPow x 0 = one := rfl
theorem ringPow_one (x : α) : ringPow x 1 = x := one_mul x

theorem ringPow_add (x : α) (m : Nat) : ∀ n : Nat,
    ringPow x (m + n) = mul (ringPow x m) (ringPow x n)
  | 0 => by simp [ringPow, mul_one]
  | n + 1 => by
    rw [Nat.add_succ, ringPow, ringPow, ringPow_add x m n, mul_assoc]

theorem ringPow_mul_comm (x : α) (n : Nat) :
    mul x (ringPow x n) = mul (ringPow x n) x := by
  induction n with
  | zero => rw [ringPow_zero, mul_one, one_mul]
  | succ k ih =>
    rw [ringPow, ← mul_assoc, ih, mul_assoc]

theorem ringPow_pow2_sq (x : α) (k : Nat) :
    mul (ringPow x (2 ^ k)) (ringPow x (2 ^ k)) = ringPow x (2 ^ (k + 1)) := by
  have h : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by omega
  rw [h, ringPow_add]

/-- Nilpotent Euler-Neumann product:
- `eulerProd 0 L = 1`
- `eulerProd 1 L = 1 - L`
- `eulerProd (k + 1) L = eulerProd k L * (1 + L^{2^k})` for `k >= 1`. -/
def eulerProd : Nat → α → α
  | 0, _ => one
  | 1, L => sub one L
  | k + 2, L => mul (eulerProd (k + 1) L) (add one (ringPow L (2 ^ (k + 1))))

theorem eulerProd_comm_L (L : α) : ∀ k : Nat,
    mul L (eulerProd k L) = mul (eulerProd k L) L
  | 0 => by simp [eulerProd, one_mul, mul_one]
  | 1 => by
    simp only [eulerProd, sub]
    rw [left_distrib, right_distrib, mul_one, one_mul, mul_neg, neg_mul]
  | k + 2 => by
    simp only [eulerProd]
    have ih := eulerProd_comm_L L (k + 1)
    have hpow : mul L (add one (ringPow L (2 ^ (k + 1)))) =
        mul (add one (ringPow L (2 ^ (k + 1)))) L := by
      rw [left_distrib, right_distrib, mul_one, one_mul, ringPow_mul_comm]
    calc mul L (mul (eulerProd (k + 1) L) (add one (ringPow L (2 ^ (k + 1)))))
        = mul (mul L (eulerProd (k + 1) L)) (add one (ringPow L (2 ^ (k + 1)))) :=
            (mul_assoc _ _ _).symm
      _ = mul (mul (eulerProd (k + 1) L) L) (add one (ringPow L (2 ^ (k + 1)))) := by rw [ih]
      _ = mul (eulerProd (k + 1) L) (mul L (add one (ringPow L (2 ^ (k + 1))))) :=
            mul_assoc _ _ _
      _ = mul (eulerProd (k + 1) L) (mul (add one (ringPow L (2 ^ (k + 1)))) L) := by rw [hpow]
      _ = mul (mul (eulerProd (k + 1) L) (add one (ringPow L (2 ^ (k + 1))))) L :=
            (mul_assoc _ _ _).symm

theorem eulerProd_comm_one_add (L : α) (k : Nat) :
    mul (add one L) (eulerProd k L) = mul (eulerProd k L) (add one L) := by
  rw [right_distrib, left_distrib, one_mul, mul_one, eulerProd_comm_L]

/-- Unconditional telescoping identity: `(1 + L) * eulerProd (k + 1) L = 1 - L^{2^(k+1)}`. -/
theorem euler_neumann_telescope (L : α) : ∀ k : Nat,
    mul (add one L) (eulerProd (k + 1) L) = sub one (ringPow L (2 ^ (k + 1)))
  | 0 => by
    simp only [eulerProd]
    have h := one_add_mul_one_sub L
    have h2 : ringPow L 2 = mul L L := by
      simp [ringPow, one_mul]
    rw [Nat.zero_add, Nat.pow_one, h2]
    exact h
  | k + 1 => by
    simp only [eulerProd]
    rw [← mul_assoc, euler_neumann_telescope L k]
    rw [one_sub_mul_one_add, ringPow_pow2_sq]

/-- Master Theorem: If `L^{2^k} = 0`, `eulerProd k L` is both the right and left inverse of `1 + L`. -/
theorem euler_neumann_exact (k : Nat) (L : α) (hnil : ringPow L (2 ^ k) = zero) :
    mul (add one L) (eulerProd k L) = one ∧ mul (eulerProd k L) (add one L) = one := by
  cases k with
  | zero =>
    simp only [Nat.pow_zero, ringPow_one] at hnil
    simp [eulerProd, hnil, add_zero, one_mul]
  | succ k' =>
    have hR : mul (add one L) (eulerProd (k' + 1) L) = one := by
      rw [euler_neumann_telescope L k', hnil, sub_zero]
    have hL : mul (eulerProd (k' + 1) L) (add one L) = one := by
      rw [← eulerProd_comm_one_add, hR]
    exact ⟨hR, hL⟩

theorem schur_merge_nilpotent2_exact (U : α) (hnil : ringPow U 2 = zero) :
    mul (add one U) (sub one U) = one ∧ mul (sub one U) (add one U) = one :=
  euler_neumann_exact 1 U hnil

theorem leaf4_wy_exact (L : α) (hnil : ringPow L 4 = zero) :
    mul (add one L) (mul (sub one L) (add one (ringPow L 2))) = one ∧
    mul (mul (sub one L) (add one (ringPow L 2))) (add one L) = one :=
  euler_neumann_exact 2 L hnil

theorem tree_wy_depth7_exact (L : α) (hnil : ringPow L 8 = zero) :
    mul (add one L) (eulerProd 3 L) = one ∧ mul (eulerProd 3 L) (add one L) = one :=
  euler_neumann_exact 3 L hnil

theorem chunk_wy_m32_exact (L : α) (hnil : ringPow L 32 = zero) :
    mul (add one L) (eulerProd 5 L) = one ∧ mul (eulerProd 5 L) (add one L) = one :=
  euler_neumann_exact 5 L hnil

theorem chunk_wy_m64_exact (L : α) (hnil : ringPow L 64 = zero) :
    mul (add one L) (eulerProd 6 L) = one ∧ mul (eulerProd 6 L) (add one L) = one :=
  euler_neumann_exact 6 L hnil

/-! ### 2. Hierarchical Block Schur-Euler Exactness (`2x2` and `3x3` Parallel Merge) -/

/-- Exact 2x2 block lower-triangular Schur-Euler merge (`4 -> 8` diagonal block merge). -/
theorem block2x2_schur_euler_exact (A00 B00 A11 B11 L10 : α)
    (_h0R : mul A00 B00 = one) (h0L : mul B00 A00 = one)
    (h1R : mul A11 B11 = one) (_h1L : mul B11 A11 = one) :
    let B10 := neg (mul B11 (mul L10 B00))
    add (mul L10 B00) (mul A11 B10) = zero ∧
    add (mul B10 A00) (mul B11 L10) = zero := by
  intro B10
  constructor
  · change add (mul L10 B00) (mul A11 (neg (mul B11 (mul L10 B00)))) = zero
    rw [mul_neg, ← mul_assoc A11 B11, h1R, one_mul, add_neg]
  · change add (mul (neg (mul B11 (mul L10 B00))) A00) (mul B11 L10) = zero
    rw [neg_mul, mul_assoc B11, mul_assoc L10, h0L, mul_one, neg_add]

/-- Exact 3x3 parallel Schur-Euler merge (`8 -> 24` in `gated_delta_product_wy.comp`
and `16 -> 48` for NAX):
  - Step 1: `T10 = L10 * B00`, `T20 = L20 * B00`, `T21 = L21 * B11`
  - Step 2: `B10 = -(B11 * T10)`, `B21 = -(B22 * T21)`, `Z20 = -(B22 * T20)`
  - Step 3: `B20 = Z20 - B21 * T10`
Proves all 3 right-inverse and all 3 left-inverse off-diagonal block equations. -/
theorem block3x3_schur_euler_exact (A00 B00 A11 B11 A22 B22 L10 L20 L21 : α)
    (h0R : mul A00 B00 = one) (h0L : mul B00 A00 = one)
    (h1R : mul A11 B11 = one) (h1L : mul B11 A11 = one)
    (h2R : mul A22 B22 = one) (h2L : mul B22 A22 = one) :
    let T10 := mul L10 B00
    let T20 := mul L20 B00
    let T21 := mul L21 B11
    let B10 := neg (mul B11 T10)
    let B21 := neg (mul B22 T21)
    let Z20 := neg (mul B22 T20)
    let B20 := sub Z20 (mul B21 T10)
    (add (mul L10 B00) (mul A11 B10) = zero) ∧
    (add (mul L21 B11) (mul A22 B21) = zero) ∧
    (add (add (mul L20 B00) (mul L21 B10)) (mul A22 B20) = zero) ∧
    (add (mul B10 A00) (mul B11 L10) = zero) ∧
    (add (mul B21 A11) (mul B22 L21) = zero) ∧
    (add (add (mul B20 A00) (mul B21 L10)) (mul B22 L20) = zero) := by
  intro T10 T20 T21 B10 B21 Z20 B20
  have hR10 : add (mul L10 B00) (mul A11 B10) = zero :=
    (block2x2_schur_euler_exact A00 B00 A11 B11 L10 h0R h0L h1R h1L).1
  have hL10 : add (mul B10 A00) (mul B11 L10) = zero :=
    (block2x2_schur_euler_exact A00 B00 A11 B11 L10 h0R h0L h1R h1L).2
  have hR21 : add (mul L21 B11) (mul A22 B21) = zero :=
    (block2x2_schur_euler_exact A11 B11 A22 B22 L21 h1R h1L h2R h2L).1
  have hL21 : add (mul B21 A11) (mul B22 L21) = zero :=
    (block2x2_schur_euler_exact A11 B11 A22 B22 L21 h1R h1L h2R h2L).2
  have hA22_B20 : mul A22 B20 = add (neg T20) (mul T21 T10) := by
    change mul A22 (add (neg (mul B22 T20)) (neg (mul (neg (mul B22 T21)) T10))) = _
    rw [left_distrib, mul_neg, ← mul_assoc A22 B22, h2R, one_mul]
    rw [neg_mul, neg_neg, ← mul_assoc A22 (mul B22 T21), ← mul_assoc A22 B22, h2R, one_mul]
  have hR20 : add (add (mul L20 B00) (mul L21 B10)) (mul A22 B20) = zero := by
    have hL21_B10 : mul L21 B10 = neg (mul T21 T10) := by
      change mul L21 (neg (mul B11 T10)) = neg (mul (mul L21 B11) T10)
      rw [mul_neg, mul_assoc]
    rw [hA22_B20, hL21_B10]
    change add (add T20 (neg (mul T21 T10))) (add (neg T20) (mul T21 T10)) = zero
    calc add (add T20 (neg (mul T21 T10))) (add (neg T20) (mul T21 T10))
        = add T20 (add (neg (mul T21 T10)) (add (neg T20) (mul T21 T10))) := add_assoc _ _ _
      _ = add T20 (add (neg T20) (add (neg (mul T21 T10)) (mul T21 T10))) := by
          rw [← add_assoc (neg (mul T21 T10)), add_comm (neg (mul T21 T10)) (neg T20), add_assoc]
      _ = add T20 (add (neg T20) zero) := by rw [neg_add]
      _ = add T20 (neg T20) := by rw [add_zero]
      _ = zero := add_neg T20
  have hL20 : add (add (mul B20 A00) (mul B21 L10)) (mul B22 L20) = zero := by
    have hT10A0 : mul T10 A00 = L10 := by
      change mul (mul L10 B00) A00 = L10
      rw [mul_assoc, h0L, mul_one]
    have hT20A0 : mul T20 A00 = L20 := by
      change mul (mul L20 B00) A00 = L20
      rw [mul_assoc, h0L, mul_one]
    have hB20A0 : mul B20 A00 = add (neg (mul B22 L20)) (neg (mul B21 L10)) := by
      change mul (add (neg (mul B22 T20)) (neg (mul B21 T10))) A00 = _
      rw [right_distrib, neg_mul, neg_mul, mul_assoc B22, hT20A0, mul_assoc B21, hT10A0]
    rw [hB20A0]
    calc add (add (add (neg (mul B22 L20)) (neg (mul B21 L10))) (mul B21 L10)) (mul B22 L20)
        = add (add (neg (mul B22 L20)) (add (neg (mul B21 L10)) (mul B21 L10))) (mul B22 L20) := by
            rw [add_assoc (neg (mul B22 L20))]
      _ = add (add (neg (mul B22 L20)) zero) (mul B22 L20) := by rw [neg_add]
      _ = add (neg (mul B22 L20)) (mul B22 L20) := by rw [add_zero]
      _ = zero := neg_add _
  exact ⟨hR10, hR21, hR20, hL10, hL21, hL20⟩

end WyRing

/-! ### 3. Concrete `n x n` Integer Matrices & Strict Lower-Triangular / Tree Nilpotency -/

abbrev IntMat (n : Nat) := Fin n → Fin n → Int

def finSum {n : Nat} (f : Fin n → Int) : (m : Nat) → m ≤ n → Int
  | 0, _ => 0
  | m + 1, hm => finSum f m (Nat.le_of_succ_le hm) + f ⟨m, hm⟩

def sumAll {n : Nat} (f : Fin n → Int) : Int :=
  finSum f n (Nat.le_refl n)

private theorem finSum_congr {n : Nat} (f g : Fin n → Int) (h : ∀ x, f x = g x) :
    ∀ (m : Nat) (hm : m ≤ n), finSum f m hm = finSum g m hm
  | 0, _ => rfl
  | m + 1, hm => by
    simp only [finSum]
    rw [finSum_congr f g h m (Nat.le_of_succ_le hm), h ⟨m, hm⟩]

private theorem finSum_zero {n : Nat} :
    ∀ (m : Nat) (hm : m ≤ n), finSum (fun _ : Fin n => (0 : Int)) m hm = 0
  | 0, _ => rfl
  | m + 1, hm => by
    simp only [finSum, Int.add_zero]
    exact finSum_zero m (Nat.le_of_succ_le hm)

private theorem finSum_eq_zero {n : Nat} (f : Fin n → Int) (hf : ∀ x : Fin n, f x = 0) :
    ∀ (m : Nat) (hm : m ≤ n), finSum f m hm = 0 := by
  intro m hm
  rw [finSum_congr f (fun _ => 0) hf m hm]
  exact finSum_zero m hm

private theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    ∀ (m : Nat) (hm : m ≤ n),
      finSum (fun x => f x + g x) m hm = finSum f m hm + finSum g m hm
  | 0, _ => by simp [finSum]
  | m + 1, hm => by
    simp only [finSum]
    rw [finSum_add f g m (Nat.le_of_succ_le hm)]
    omega

private theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    ∀ (m : Nat) (hm : m ≤ n),
      c * finSum f m hm = finSum (fun x => c * f x) m hm
  | 0, _ => by simp [finSum]
  | m + 1, hm => by
    simp only [finSum, Int.mul_add]
    rw [finSum_mul_left c f m (Nat.le_of_succ_le hm)]

private theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    ∀ (m : Nat) (hm : m ≤ n),
      finSum f m hm * c = finSum (fun x => f x * c) m hm
  | 0, _ => by simp [finSum]
  | m + 1, hm => by
    simp only [finSum, Int.add_mul]
    rw [finSum_mul_right f c m (Nat.le_of_succ_le hm)]

private theorem finSum_swap {n : Nat} (f : Fin n → Fin n → Int) :
    ∀ (m1 : Nat) (hm1 : m1 ≤ n) (m2 : Nat) (hm2 : m2 ≤ n),
      finSum (fun x => finSum (fun y => f x y) m2 hm2) m1 hm1 =
      finSum (fun y => finSum (fun x => f x y) m1 hm1) m2 hm2
  | 0, _, m2, hm2 => by
    simp only [finSum]
    symm
    exact finSum_zero m2 hm2
  | m1 + 1, hm1, m2, hm2 => by
    simp only [finSum]
    rw [finSum_swap f m1 (Nat.le_of_succ_le hm1) m2 hm2]
    rw [← finSum_add]

private theorem finSum_delta_left {n : Nat} (i : Fin n) (f : Fin n → Int) :
    ∀ (m : Nat) (hm : m ≤ n),
      finSum (fun k => (if i = k then (1 : Int) else 0) * f k) m hm =
      if i.val < m then f i else 0
  | 0, _ => by simp [finSum]
  | m + 1, hm => by
    simp only [finSum]
    rw [finSum_delta_left i f m (Nat.le_of_succ_le hm)]
    by_cases hlt : i.val < m
    · have hne : i ≠ ⟨m, hm⟩ := by
        intro heq
        have : i.val = m := congrArg Fin.val heq
        omega
      have hlt' : i.val < m + 1 := Nat.lt_succ_of_lt hlt
      simp [hlt, hlt', hne]
    · by_cases heq : i.val = m
      · have hfeq : i = ⟨m, hm⟩ := Fin.ext heq
        simp [hfeq]
      · have hne : i ≠ ⟨m, hm⟩ := by
          intro h
          exact heq (congrArg Fin.val h)
        have hlt' : ¬(i.val < m + 1) := by omega
        simp [hlt, hlt', hne]

private theorem finSum_delta_right {n : Nat} (j : Fin n) (f : Fin n → Int) :
    ∀ (m : Nat) (hm : m ≤ n),
      finSum (fun k => f k * (if k = j then (1 : Int) else 0)) m hm =
      if j.val < m then f j else 0
  | 0, _ => by simp [finSum]
  | m + 1, hm => by
    simp only [finSum]
    rw [finSum_delta_right j f m (Nat.le_of_succ_le hm)]
    by_cases hlt : j.val < m
    · have hne : (⟨m, hm⟩ : Fin n) ≠ j := by
        intro heq
        have : m = j.val := congrArg Fin.val heq
        omega
      have hlt' : j.val < m + 1 := Nat.lt_succ_of_lt hlt
      simp [hlt, hlt', hne]
    · by_cases heq : j.val = m
      · have hfeq : (⟨m, hm⟩ : Fin n) = j := Fin.ext heq.symm
        have hlt' : j.val < m + 1 := by omega
        simp [hlt, hlt', hfeq]
      · have hne : (⟨m, hm⟩ : Fin n) ≠ j := by
          intro h
          exact heq (congrArg Fin.val h).symm
        have hlt' : ¬(j.val < m + 1) := by omega
        simp [hlt, hlt', hne]

def matZero {n : Nat} : IntMat n := fun _ _ => 0
def matOne {n : Nat} : IntMat n := fun i j => if i = j then 1 else 0
def matAdd {n : Nat} (A B : IntMat n) : IntMat n := fun i j => A i j + B i j
def matNeg {n : Nat} (A : IntMat n) : IntMat n := fun i j => -A i j
def matMul {n : Nat} (A B : IntMat n) : IntMat n :=
  fun i j => sumAll (fun k => A i k * B k j)

instance instWyRingIntMat (n : Nat) : WyRing (IntMat n) where
  zero := matZero
  one := matOne
  add := matAdd
  neg := matNeg
  mul := matMul
  add_assoc A B C := by funext i j; simp only [matAdd]; omega
  add_comm A B := by funext i j; simp only [matAdd]; omega
  zero_add A := by funext i j; simp only [matAdd, matZero]; omega
  add_neg A := by funext i j; simp only [matAdd, matNeg, matZero]; omega
  mul_assoc A B C := by
    funext i j
    simp only [matMul, sumAll]
    have hL : finSum (fun k => finSum (fun r => A i r * B r k) n (Nat.le_refl n) * C k j) n (Nat.le_refl n) =
        finSum (fun k => finSum (fun r => (A i r * B r k) * C k j) n (Nat.le_refl n)) n (Nat.le_refl n) := by
      apply finSum_congr
      intro k
      exact finSum_mul_right (fun r => A i r * B r k) (C k j) n (Nat.le_refl n)
    have hR : finSum (fun r => A i r * finSum (fun k => B r k * C k j) n (Nat.le_refl n)) n (Nat.le_refl n) =
        finSum (fun r => finSum (fun k => A i r * (B r k * C k j)) n (Nat.le_refl n)) n (Nat.le_refl n) := by
      apply finSum_congr
      intro r
      exact finSum_mul_left (A i r) (fun k => B r k * C k j) n (Nat.le_refl n)
    rw [hL, hR, finSum_swap]
    apply finSum_congr
    intro r
    apply finSum_congr
    intro k
    exact Int.mul_assoc (A i r) (B r k) (C k j)
  one_mul A := by
    funext i j
    simp only [matMul, matOne, sumAll]
    rw [finSum_delta_left i (fun k => A k j) n (Nat.le_refl n)]
    simp [i.isLt]
  mul_one A := by
    funext i j
    simp only [matMul, matOne, sumAll]
    rw [finSum_delta_right j (fun k => A i k) n (Nat.le_refl n)]
    simp [j.isLt]
  left_distrib A B C := by
    funext i j
    simp only [matMul, matAdd, sumAll]
    rw [← finSum_add]
    apply finSum_congr
    intro k
    exact Int.mul_add (A i k) (B k j) (C k j)
  right_distrib A B C := by
    funext i j
    simp only [matMul, matAdd, sumAll]
    rw [← finSum_add]
    apply finSum_congr
    intro k
    exact Int.add_mul (A i k) (B i k) (C k j)

abbrev matPow {n : Nat} (L : IntMat n) (k : Nat) : IntMat n :=
  WyRing.ringPow L k

def IsStrictLower {n : Nat} (L : IntMat n) : Prop :=
  ∀ i j : Fin n, i.val ≤ j.val → L i j = 0

theorem strict_lower_pow_band {n : Nat} (L : IntMat n) (hL : IsStrictLower L) :
    ∀ (k : Nat) (i j : Fin n), i.val < j.val + k → matPow L k i j = 0
  | 0, i, j, hij => by
    simp only [matPow, WyRing.ringPow, WyRing.one, matOne]
    have hne : i ≠ j := by
      intro heq
      have : i.val = j.val := congrArg Fin.val heq
      omega
    simp [hne]
  | k + 1, i, j, hij => by
    change sumAll (fun r => matPow L k i r * L r j) = 0
    unfold sumAll
    apply finSum_eq_zero
    intro r
    by_cases hr : r.val ≤ j.val
    · rw [hL r j hr, Int.mul_zero]
    · have hlt : i.val < r.val + k := by omega
      rw [strict_lower_pow_band L hL k i r hlt, Int.zero_mul]

theorem strict_lower_tri_nilpotent {n : Nat} (L : IntMat n) (hL : IsStrictLower L) :
    matPow L n = matZero := by
  funext i j
  exact strict_lower_pow_band L hL n i j (by have := i.isLt; omega)

theorem matPow_zero_of_le {n : Nat} (L : IntMat n) {m k : Nat}
    (hm : matPow L m = matZero) (hle : m ≤ k) : matPow L k = matZero := by
  have hk : k = m + (k - m) := by omega
  unfold matPow at hm ⊢
  rw [hk, WyRing.ringPow_add, hm]
  exact WyRing.zero_mul (WyRing.ringPow L (k - m))

theorem strict_lower_euler_exact {n k : Nat} (L : IntMat n)
    (hL : IsStrictLower L) (hn : n ≤ 2 ^ k) :
    matMul (matAdd matOne L) (WyRing.eulerProd k L) = matOne ∧
    matMul (WyRing.eulerProd k L) (matAdd matOne L) = matOne :=
  WyRing.euler_neumann_exact k L (matPow_zero_of_le L (strict_lower_tri_nilpotent L hL) hn)

def IsTreeAncestorLower {n : Nat} (depth : Fin n → Nat) (L : IntMat n) : Prop :=
  ∀ i j : Fin n, depth i ≤ depth j → L i j = 0

theorem tree_ancestor_pow_depth {n : Nat} (depth : Fin n → Nat) (L : IntMat n)
    (hT : IsTreeAncestorLower depth L) :
    ∀ (k : Nat) (i j : Fin n), depth i < depth j + k → matPow L k i j = 0
  | 0, i, j, hij => by
    simp only [matPow, WyRing.ringPow, WyRing.one, matOne]
    have hne : i ≠ j := by
      intro heq
      subst heq
      omega
    simp [hne]
  | k + 1, i, j, hij => by
    change sumAll (fun r => matPow L k i r * L r j) = 0
    unfold sumAll
    apply finSum_eq_zero
    intro r
    by_cases hr : depth r ≤ depth j
    · rw [hT r j hr, Int.mul_zero]
    · have hlt : depth i < depth r + k := by omega
      rw [tree_ancestor_pow_depth depth L hT k i r hlt, Int.zero_mul]

theorem tree_ancestor_nilpotent {n D : Nat} (depth : Fin n → Nat) (L : IntMat n)
    (hbound : ∀ i : Fin n, depth i ≤ D) (hT : IsTreeAncestorLower depth L) :
    matPow L (D + 1) = matZero := by
  funext i j
  exact tree_ancestor_pow_depth depth L hT (D + 1) i j (by have := hbound i; omega)

theorem tree_ancestor_euler_exact {n D k : Nat} (depth : Fin n → Nat) (L : IntMat n)
    (hbound : ∀ i : Fin n, depth i ≤ D) (hT : IsTreeAncestorLower depth L)
    (hD : D + 1 ≤ 2 ^ k) :
    matMul (matAdd matOne L) (WyRing.eulerProd k L) = matOne ∧
    matMul (WyRing.eulerProd k L) (matAdd matOne L) = matOne :=
  WyRing.euler_neumann_exact k L (matPow_zero_of_le L (tree_ancestor_nilpotent depth L hbound hT) hD)

/-! ### 4. Omarchy-MLX 3-Stage Decoupled Vulkan Coopmat GDP Geometry & SRAM Certificate -/

def gdpChunkTokens : Nat := 8
def gdpHouseholder : Nat := 3
def gdpMicroSteps : Nat := gdpChunkTokens * gdpHouseholder  -- 24
def gdpDiagBlock : Nat := 8
def gdpDiagBlocks : Nat := 3
def gdpLeafSize : Nat := 4
def gdpEulerK : Nat := 5                                    -- 2^5 = 32 >= 24
def gdpDk128 : Nat := 128
def gdpDk64 : Nat := 64
def gdpScanDvTile : Nat := 8
def gdpOutDvTile : Nat := 8
def gdpTgSramLimit : Nat := 32768
def gdpDualOccSramLimit : Nat := 16384

-- Stage 1 (`WY_STAGE = 1`, 4 SGs = 128 threads): exact shared memory bytes
def prepSramKQ (dk : Nat) : Nat := (gdpMicroSteps + gdpChunkTokens) * dk * 4
def prepSramBlk : Nat := 6 * gdpDiagBlock * gdpDiagBlock * 4      -- 1,536 B
def prepSramT : Nat := 3 * gdpDiagBlock * gdpDiagBlock * 4        --   768 B
def prepSramZ20 : Nat := gdpDiagBlock * gdpDiagBlock * 4          --   256 B
def prepSramDec : Nat := gdpChunkTokens * gdpChunkTokens * 4      --   256 B
def prepSramMeta : Nat := 64 * 4                                  --   256 B
def prepSramTotal (dk : Nat) : Nat :=
  prepSramKQ dk + prepSramBlk + prepSramT + prepSramZ20 + prepSramDec + prepSramMeta
-- Phase 5 reuses dead `sKQ` as `sBV[24 * 32]` (3,072 B) after a workgroup barrier.
def prepPhase5BvBytes : Nat := gdpMicroSteps * 32 * 4             -- 3,072 B

-- Stage 2 (`WY_STAGE = 2`, 1 SG = 32 threads, DvTile = 8, zero WG barriers):
def scanSramState (dk : Nat) : Nat := (dk / 8) * 64 * 4           -- 4,096 B (dk=128) / 2,048 B (dk=64)
def scanSramW : Nat := gdpDiagBlocks * 64 * 4                     --   768 B
def scanSramTotal (dk : Nat) : Nat := scanSramState dk + scanSramW

-- Stage 3 (`WY_STAGE = 3`, 1 SG = 32 threads, DvTile = 8, direct tiled loads):
def outSramTotal : Nat := 64 * 4                                  --   256 B

-- Packed FP32 workspace section strides (bytes per chunk / per (chunk, dv8)):
def wsWkqBytes (dk : Nat) : Nat := (gdpMicroSteps + gdpChunkTokens) * dk * 4
def wsKendBytes (dk : Nat) : Nat := gdpMicroSteps * dk * 4
def wsUwPerDv8Bytes : Nat := gdpDiagBlocks * 64 * 4               --   768 B
def wsQkBytes : Nat := gdpDiagBlocks * 64 * 4                     --   768 B
def wsQsPerDv8Bytes : Nat := 64 * 4                               --   256 B
def wsMetaBytes : Nat := 16 * 4                                   --    64 B
def wsFixedBytes (dk : Nat) : Nat :=
  wsWkqBytes dk + wsKendBytes dk + wsQkBytes + wsMetaBytes
def wsPerDv8Bytes : Nat := wsUwPerDv8Bytes + wsQsPerDv8Bytes      -- 1,024 B

/-- Master geometry, TG SRAM, high-occupancy ceiling, and 64-byte workspace alignment
certificate for `gated_delta_product_wy.comp` (`DK = 128` and `DK = 64`). -/
theorem omarchy_gdp_euler_wy_bounds :
    gdpMicroSteps = 24 ∧
    gdpMicroSteps ≤ 2 ^ gdpEulerK ∧
    gdpDiagBlocks * gdpDiagBlock = gdpMicroSteps ∧
    gdpLeafSize = 2 ^ 2 ∧
    gdpDiagBlock = 2 * gdpLeafSize ∧
    prepSramTotal gdpDk128 = 19456 ∧
    prepSramTotal gdpDk128 ≤ gdpTgSramLimit ∧
    prepSramTotal gdpDk64 = 11264 ∧
    prepSramTotal gdpDk64 ≤ gdpDualOccSramLimit ∧
    prepPhase5BvBytes ≤ prepSramKQ gdpDk64 ∧
    prepPhase5BvBytes ≤ prepSramKQ gdpDk128 ∧
    scanSramTotal gdpDk128 = 4864 ∧
    6 * scanSramTotal gdpDk128 ≤ gdpTgSramLimit ∧
    scanSramTotal gdpDk64 = 2816 ∧
    11 * scanSramTotal gdpDk64 ≤ gdpTgSramLimit ∧
    outSramTotal = 256 ∧
    wsFixedBytes gdpDk128 = 29504 ∧
    wsFixedBytes gdpDk64 = 15168 ∧
    wsPerDv8Bytes = 1024 ∧
    wsWkqBytes gdpDk128 % 64 = 0 ∧
    wsWkqBytes gdpDk64 % 64 = 0 ∧
    wsKendBytes gdpDk128 % 64 = 0 ∧
    wsKendBytes gdpDk64 % 64 = 0 ∧
    wsUwPerDv8Bytes % 64 = 0 ∧
    wsQkBytes % 64 = 0 ∧
    wsQsPerDv8Bytes % 64 = 0 ∧
    wsMetaBytes % 64 = 0 := by
  decide

/-! ### 5. Metal 4 NAX (`matmul2d`, `M = 48 = 3 x 16`) Geometry & SRAM Certificate -/

def m4ChunkTokens : Nat := 16
def m4Householder : Nat := 3
def m4MicroSteps : Nat := m4ChunkTokens * m4Householder           -- 48
def m4DiagBlock : Nat := 16
def m4DiagBlocks : Nat := 3
def m4EulerK : Nat := 6                                           -- 2^6 = 64 >= 48
def m4PrepSramKQ : Nat := (m4MicroSteps + m4ChunkTokens) * 128 * 2 -- 16,384 B (half)
def m4PrepSramPool : Nat := 3072 * 2                              --  6,144 B (half)
def m4PrepSramDec : Nat := 16 * 16 * 4                            --  1,024 B (float)
def m4PrepSramMeta : Nat := 128 * 4                               --    512 B (float)
def m4PrepSramTotal : Nat :=
  m4PrepSramKQ + m4PrepSramPool + m4PrepSramDec + m4PrepSramMeta  -- 24,064 B
def m4PrepQReuseBytes : Nat := m4ChunkTokens * 128 * 2            --  4,096 B
def m4PrepTmpFBytes : Nat := 256 * 4                              --  1,024 B
def m4PrepBvBytes : Nat := m4MicroSteps * 32 * 2                  --  3,072 B
def m4PrepDiagF32Bytes : Nat := 3 * 256 * 4                       --  3,072 B
def m4ScanSramTotal : Nat := 32 * 128 * 2 + 3 * 32 * 16 * 2 + 16 * 4 -- 11,328 B
def m4WsWkqBytes : Nat := 64 * 128 * 2                            -- 16,384 B
def m4WsKendBytes : Nat := 48 * 128 * 2                           -- 12,288 B
def m4WsUwPerVtBytes : Nat := 48 * 32 * 2                         --  3,072 B
def m4WsQkBytes : Nat := 3 * 16 * 16 * 2                          --  1,536 B
def m4WsQsPerVtBytes : Nat := 16 * 32 * 4                         --  2,048 B
def m4WsMetaBytes : Nat := 16 * 4                                 --     64 B

/-- Master geometry, TG SRAM, dual-occupancy ceiling, alias-safety, and 64-byte workspace
alignment certificate for the Metal 4 `gdp_m4_wy48_*` kernels (`M = 48 = 3 x 16`). -/
theorem omarchy_gdp_m4_wy48_bounds :
    m4MicroSteps = 48 ∧
    m4MicroSteps ≤ 2 ^ m4EulerK ∧
    m4DiagBlocks * m4DiagBlock = m4MicroSteps ∧
    m4DiagBlock = 4 * gdpLeafSize ∧
    m4PrepSramTotal = 24064 ∧
    m4PrepSramTotal ≤ gdpTgSramLimit ∧
    m4PrepTmpFBytes ≤ m4PrepQReuseBytes ∧
    m4PrepBvBytes ≤ m4PrepSramKQ ∧
    m4PrepDiagF32Bytes ≤ m4PrepSramPool / 2 ∧
    m4ScanSramTotal = 11328 ∧
    m4ScanSramTotal ≤ gdpDualOccSramLimit ∧
    m4WsWkqBytes % 64 = 0 ∧
    m4WsKendBytes % 64 = 0 ∧
    m4WsUwPerVtBytes % 64 = 0 ∧
    m4WsQkBytes % 64 = 0 ∧
    m4WsQsPerVtBytes % 64 = 0 ∧
    m4WsMetaBytes % 64 = 0 := by
  decide

end SchurEulerWy
