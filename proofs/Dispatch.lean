/- Host decision subtrees, not an assertion that two GPU instructions round alike.
   Device tags are resolved before this model; no environment threshold overrides. -/
namespace Dispatch

-- qmm_prefill_select.h and qmm_coopmat.comp: SHIFT_M shifts the
-- last tile's loads back but suppresses overlapping stores.
def shift (enabled : Bool) (m rows : Nat) : Bool :=
  enabled && rows != 0 && m >= rows && m % rows != 0

theorem drain_once {m rows base row : Nat} (ok : shift true m rows = true)
    (tail : base < m ∧ m < base + rows) :
    (∃ r < rows, min base (m - rows) + r = row ∧ row ≥ base) ↔
      base ≤ row ∧ row < m := by
  simp [shift] at ok
  constructor
  · rintro ⟨r, hr, he, hd⟩; omega
  · intro h; exact ⟨row - (m - rows), by omega, by omega, by omega⟩

-- A cooperative multiply/add is one opaque ordered step per MAT slice.
-- No associativity: a different tree is observably different.
inductive ExprTree where
  | zero
  | mma (k : Nat) (acc : ExprTree)
  deriving DecidableEq

def serial : Nat → ExprTree
  | 0 => .zero
  | n + 1 => .mma n (serial n)

def inner (base : Nat) (acc : ExprTree) : Nat → ExprTree
  | 0 => acc
  | j + 1 => .mma (base + j) (inner base acc j)

def staged (step : Nat) : Nat → ExprTree
  | 0 => .zero
  | n + 1 => inner (n * step) (staged step n) step

theorem inner_order (base j : Nat) : inner base (serial base) j = serial (base + j) := by
  induction j with
  | zero => rfl
  | succ j ih => rw [inner, ih, ← Nat.add_assoc, serial]

theorem qmm_order (step tiles : Nat) : staged step tiles = serial (tiles * step) := by
  induction tiles with
  | zero => simp [staged, serial]
  | succ n ih => rw [staged, ih, inner_order, Nat.succ_mul]

inductive Part where
  | g13g | g13c | g14c | g17c | g13s | g14g | g16s | bmg | g15s | rtx5060ti | other

-- device.h: sdpa_split_min_keys, sdpa_split_wide_min_keys.
def narrow : Part → Nat
  | .g13g => 128
  | .g13c => 256
  | .g14c | .g17c => 768
  | .g13s | .g14g | .g15s => 192
  | .bmg => 512
  | .rtx5060ti => 0
  | _ => 320

def wide : Part → Nat
  | .g14c | .g17c | .g16s => 768
  | .g15s => 1408
  | .g13c => 320
  | p => narrow p

def splitDefault (p : Part) (dim keys : Nat) : Bool :=
  let threshold := if dim = 256 then wide p else narrow p
  threshold != 0 && keys >= threshold

-- Wide heads can defer the default, never move it earlier. Zero disables it.
theorem wide_refines_narrow (p : Part) (keys : Nat)
    (h : splitDefault p 256 keys = true) : splitDefault p 128 keys = true := by
  cases p <;> simp [splitDefault, narrow, wide] at * <;> omega

-- primitives.cpp: split_wanted, after capability checks. An explicit
-- override wins; the f16 fallback does not depend on the BF16 threshold.
inductive Override where | force | disable | auto

def wanted (o : Override) (fallback pin32 policy : Bool) :=
  match o with
  | .force => true
  | .disable => false
  | .auto => fallback || (pin32 && policy)

theorem f16_floor (keys : Nat) (pin32 : Bool) :
    wanted .auto true pin32 (splitDefault .rtx5060ti 128 keys) ≠
    wanted .disable true pin32 (splitDefault .rtx5060ti 128 keys) := by
  simp [wanted]
end Dispatch
