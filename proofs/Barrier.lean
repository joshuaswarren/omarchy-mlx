import Lean

/- Workgroup shared-memory model after Lachesis (Lean 4 race-, fault- and
   deadlock-freedom proofs for GPU kernels): one workgroup of `n` threads in
   subgroups of `w`, shared-memory accesses, `barrier()`, `memoryBarrierShared()`
   and subgroup collectives. The model is the barrier-interval (epoch)
   semantics: glslang lowers `barrier()` to OpControlBarrier Workgroup
   Workgroup AcquireRelease|WorkgroupMemory (0x108) and `memoryBarrierShared()`
   to a bare OpMemoryBarrier, so only `barrier()` orders every shared access
   before it against every one after it.
   Two accesses race when different threads touch the same shared element in
   the same epoch and one writes. A fence alone advances no epoch, and a
   subgroup collective orders no shared memory. Global memory, values and
   in-bounds faults are out of scope; deadlock-freedom means every thread
   executes the same number of barriers. Kernels keep every branch that holds
   a barrier or a collective. A guard that only removes accesses may be dropped:
   extra accesses only make race-freedom harder to prove. -/
namespace Barrier

inductive Arr where
  | qrow | stream | rounded | krow | parts   -- sdpa_decode_native_rope.comp
  | scratch                                  -- qmm_vec.comp reduce_scratch
  | xstage (buf : Nat)                       -- qmm_vec.comp s_xstage[buf]
  deriving DecidableEq

structure Acc where
  arr : Arr
  idx : Nat
  write : Bool

def R (a : Arr) (i : Nat) : Acc := ⟨a, i, false⟩
def W (a : Arr) (i : Nat) : Acc := ⟨a, i, true⟩

def Conflict (x y : Acc) : Prop :=
  x.arr = y.arr ∧ x.idx = y.idx ∧ (x.write = true ∨ y.write = true)

inductive Prog where
  | skip
  | acc (f : Nat → List Acc)    -- thread t's shared accesses, program order
  | bar                          -- barrier()
  | fence                        -- memoryBarrierShared(): orders, never waits
  | sub                          -- one subgroup collective (add/max/shuffle/broadcast)
  | seq (p q : Prog)
  | ite (c : Nat → Bool) (a b : Prog)

namespace Prog

def bars : Prog → Nat → Nat
  | bar, _ => 1
  | seq p q, t => bars p t + bars q t
  | ite c a b, t => if c t then bars a t else bars b t
  | _, _ => 0

def subs : Prog → Nat → Nat
  | sub, _ => 1
  | seq p q, t => subs p t + subs q t
  | ite c a b, t => if c t then subs a t else subs b t
  | _, _ => 0

/-- Thread `t`'s shared accesses, each tagged with its epoch from `e`. -/
def ev : Prog → Nat → Nat → List (Nat × Acc)
  | acc f, t, e => (f t).map (e, ·)
  | seq p q, t, e => ev p t e ++ ev q t (e + bars p t)
  | ite c a b, t, e => if c t then ev a t e else ev b t e
  | _, _, _ => []

/-- Accesses with epochs erased; equal to `ev` on barrier-free code. -/
def accs : Prog → Nat → List Acc
  | acc f, t => f t
  | seq p q, t => accs p t ++ accs q t
  | ite c a b, t => if c t then accs a t else accs b t
  | _, _ => []

def hasBar : Prog → Bool
  | bar => true
  | seq p q => hasBar p || hasBar q
  | ite _ a b => hasBar a || hasBar b
  | _ => false

def hasSub : Prog → Bool
  | sub => true
  | seq p q => hasSub p || hasSub q
  | ite _ a b => hasSub a || hasSub b
  | _ => false

end Prog

def Uniform (n : Nat) (c : Nat → Bool) : Prop :=
  ∀ i j, i < n → j < n → c i = c j

def SubUniform (n w : Nat) (c : Nat → Bool) : Prop :=
  ∀ i j, i < n → j < n → i / w = j / w → c i = c j

/-- The static check: a branch that holds a barrier is workgroup-uniform and
    one that holds a subgroup collective is subgroup-uniform. -/
def Sync (n w : Nat) : Prog → Prop
  | .seq p q => Sync n w p ∧ Sync n w q
  | .ite c a b =>
      ((a.hasBar || b.hasBar) = true → Uniform n c) ∧
      ((a.hasSub || b.hasSub) = true → SubUniform n w c) ∧
      Sync n w a ∧ Sync n w b
  | _ => True

def DeadlockFree (n : Nat) (p : Prog) : Prop :=
  ∀ i j, i < n → j < n → p.bars i = p.bars j

/-- Every lane of a subgroup reaches the same collectives. -/
def Converged (n w : Nat) (p : Prog) : Prop :=
  ∀ i j, i < n → j < n → i / w = j / w → p.subs i = p.subs j

def RaceFree (n : Nat) (p : Prog) : Prop :=
  ∀ i j, i < n → j < n → i ≠ j →
    ∀ x ∈ p.ev i 0, ∀ y ∈ p.ev j 0, x.1 = y.1 → ¬ Conflict x.2 y.2

theorem bars_flat {p : Prog} (h : p.hasBar = false) (t : Nat) : p.bars t = 0 := by
  induction p with
  | seq p q ihp ihq | ite c p q ihp ihq =>
    simp only [Prog.hasBar, Bool.or_eq_false_iff] at h
    simp [Prog.bars, ihp h.1, ihq h.2]
  | _ => simp_all [Prog.hasBar, Prog.bars]

theorem subs_flat {p : Prog} (h : p.hasSub = false) (t : Nat) : p.subs t = 0 := by
  induction p with
  | seq p q ihp ihq | ite c p q ihp ihq =>
    simp only [Prog.hasSub, Bool.or_eq_false_iff] at h
    simp [Prog.subs, ihp h.1, ihq h.2]
  | _ => simp_all [Prog.hasSub, Prog.subs]

/-- Soundness of the barrier half of `Sync`. -/
theorem sync_deadlock_free {n w : Nat} {p : Prog} (h : Sync n w p) : DeadlockFree n p := by
  intro i j hi hj
  induction p with
  | seq p q ihp ihq => simp [Prog.bars, ihp h.1, ihq h.2]
  | ite c a b iha ihb =>
    obtain ⟨hu, -, ha, hb⟩ := h
    by_cases hbar : (a.hasBar || b.hasBar) = true
    · simp only [Prog.bars, hu hbar i j hi hj]
      split <;> simp_all
    · simp only [Bool.not_eq_true, Bool.or_eq_false_iff] at hbar
      simp [Prog.bars, bars_flat hbar.1, bars_flat hbar.2]
  | _ => rfl

/-- Soundness of the subgroup half of `Sync`. -/
theorem sync_converged {n w : Nat} {p : Prog} (h : Sync n w p) : Converged n w p := by
  intro i j hi hj hs
  induction p with
  | seq p q ihp ihq => simp [Prog.subs, ihp h.1, ihq h.2]
  | ite c a b iha ihb =>
    obtain ⟨-, hu, ha, hb⟩ := h
    by_cases hsub : (a.hasSub || b.hasSub) = true
    · simp only [Prog.subs, hu hsub i j hi hj hs]
      split <;> simp_all
    · simp only [Bool.not_eq_true, Bool.or_eq_false_iff] at hsub
      simp [Prog.subs, subs_flat hsub.1, subs_flat hsub.2]
  | _ => rfl

theorem ev_flat {p : Prog} (h : p.hasBar = false) (t e : Nat) :
    p.ev t e = (p.accs t).map (e, ·) := by
  induction p generalizing e with
  | seq p q ihp ihq =>
    simp only [Prog.hasBar, Bool.or_eq_false_iff] at h
    simp [Prog.ev, Prog.accs, ihp h.1, ihq h.2, bars_flat h.1]
  | ite c a b iha ihb =>
    simp only [Prog.hasBar, Bool.or_eq_false_iff] at h
    simp only [Prog.ev, Prog.accs]; split
    · exact iha h.1 e
    · exact ihb h.2 e
  | _ => simp_all [Prog.ev, Prog.accs, Prog.hasBar]

/-- The code between two `barrier()` calls; the type rules out a hidden one. -/
structure Block where
  prog : Prog
  flat : prog.hasBar = false := by rfl

def chain : Block → List Block → Prog
  | b, [] => b.prog
  | b, c :: cs => .seq b.prog (.seq .bar (chain c cs))

/-- A kernel written as barrier-separated blocks. -/
def phases : List Block → Prog
  | [] => .skip
  | b :: bs => chain b bs

def BlockRaceFree (n : Nat) (b : Block) : Prop :=
  ∀ i j, i < n → j < n → i ≠ j →
    ∀ x ∈ b.prog.accs i, ∀ y ∈ b.prog.accs j, ¬ Conflict x y

theorem mem_chain {b : Block} {bs : List Block} {t e : Nat} {x : Nat × Acc}
    (hx : x ∈ (chain b bs).ev t e) :
    ∃ k, ∃ h : k < (b :: bs).length, x.1 = e + k ∧ x.2 ∈ ((b :: bs)[k]).prog.accs t := by
  induction bs generalizing b e with
  | nil =>
    rw [chain, ev_flat b.flat] at hx
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hx
    exact ⟨0, by simp, rfl, ha⟩
  | cons c cs ih =>
    simp only [chain, Prog.ev, Prog.bars, bars_flat b.flat, ev_flat b.flat,
      List.mem_append, List.mem_map] at hx
    rcases hx with ⟨a, ha, rfl⟩ | hx | hx
    · exact ⟨0, by simp, rfl, ha⟩
    · simp at hx
    · obtain ⟨k, hk, he, hm⟩ := ih hx
      exact ⟨k + 1, by simp at hk ⊢; omega, by omega, by simpa using hm⟩

/-- Race-freedom of a barrier-separated kernel is race-freedom of each block. -/
theorem phases_race_free {n : Nat} {bs : List Block}
    (h : ∀ b ∈ bs, BlockRaceFree n b) : RaceFree n (phases bs) := by
  cases bs with
  | nil => intro i j _ _ _ x hx; simp [phases, Prog.ev] at hx
  | cons b bs =>
    intro i j hi hj hne x hx y hy he
    obtain ⟨k, hk, hxk, hxm⟩ := mem_chain hx
    obtain ⟨l, hl, hyl, hym⟩ := mem_chain hy
    have : k = l := by omega
    subst this
    exact h _ (List.getElem_mem hk) i j hi hj hne _ hxm _ hym

theorem phases_sync {n w : Nat} {bs : List Block}
    (h : ∀ b ∈ bs, Sync n w b.prog) : Sync n w (phases bs) := by
  cases bs with
  | nil => trivial
  | cons b bs =>
    induction bs generalizing b with
    | nil => exact h b (by simp)
    | cons c cs ih =>
      exact ⟨h b (by simp), trivial, ih c fun d hd => h d (List.mem_cons_of_mem _ hd)⟩

theorem mem_chain_of {b : Block} {bs : List Block} {t e k : Nat} {a : Acc}
    (hk : k < (b :: bs).length) (ha : a ∈ ((b :: bs)[k]).prog.accs t) :
    (e + k, a) ∈ (chain b bs).ev t e := by
  induction bs generalizing b e k with
  | nil =>
    obtain rfl : k = 0 := by simp at hk; omega
    simpa [chain, ev_flat b.flat] using ha
  | cons c cs ih =>
    simp only [chain, Prog.ev, Prog.bars, bars_flat b.flat, ev_flat b.flat,
      List.mem_append, List.mem_map]
    cases k with
    | zero => exact .inl ⟨a, ha, rfl⟩
    | succ k =>
      have := ih (e := e + 0 + 1) (by simp at hk ⊢; omega) (by simpa using ha)
      exact .inr (.inr (by simpa [Nat.add_assoc, Nat.add_comm 1 k] using this))

/-- A witness pair inside one block refutes race-freedom of the whole kernel. -/
theorem racy {n k i j : Nat} {bs : List Block} {x y : Acc} (hk : k < bs.length)
    (hi : i < n) (hj : j < n) (hne : i ≠ j)
    (hx : x ∈ bs[k].prog.accs i) (hy : y ∈ bs[k].prog.accs j) (hc : Conflict x y) :
    ¬ RaceFree n (phases bs) := by
  intro h
  cases bs with
  | nil => simp at hk
  | cons b bs =>
    exact h i j hi hj hne _ (mem_chain_of (e := 0) hk hx) _ (mem_chain_of (e := 0) hk hy)
      rfl hc

theorem phases_bars (bs : List Block) (t : Nat) : (phases bs).bars t = bs.length - 1 := by
  cases bs with
  | nil => rfl
  | cons b bs =>
    induction bs generalizing b with
    | nil => simp [phases, chain, bars_flat b.flat]
    | cons c cs ih =>
      have := ih c
      simp only [phases] at this
      simp [phases, chain, Prog.bars, bars_flat b.flat, this]; omega

/-- A workgroup-uniform early `return` keeps both properties. -/
theorem exit_race_free {n : Nat} {p : Prog} (live : Bool) (h : RaceFree n p) :
    RaceFree n (.ite (fun _ => live) p .skip) := by
  cases live
  · intro i j _ _ _ x hx; simp [Prog.ev] at hx
  · simpa [RaceFree, Prog.ev] using h

theorem exit_sync {n w : Nat} {p : Prog} (live : Bool) (h : Sync n w p) :
    Sync n w (.ite (fun _ => live) p .skip) :=
  ⟨fun _ _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl, h, trivial⟩

def Block.join (a b : Block) : Block :=
  { prog := .seq a.prog b.prog, flat := by simp [Prog.hasBar, a.flat, b.flat] }

def when (c : Nat → Bool) (f : Nat → List Acc) : Prog := .ite c (.acc f) .skip

def seqs : List Prog → Prog
  | [] => .skip
  | p :: ps => .seq p (seqs ps)

open Lean Meta Elab Tactic in
/-- Case-split every hypothesis that is a conjunction, disjunction or existential. -/
elab "split_hyps" : tactic => liftMetaTactic fun g => g.casesRec fun d => do
  let t ← instantiateMVars d.type
  return t.isAppOfArity ``And 2 || t.isAppOfArity ``Or 2 || t.isAppOfArity ``Exists 2

/-- `BlockRaceFree`: enumerate both threads' accesses, then let omega
    refute every same-element pair with a write. -/
macro "race" "[" ds:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic| (
  intro i j hi hj hne x hx y hy hc
  simp [$ds,*, Prog.accs, seqs, when] at hx hy
  split_hyps
  all_goals subst_vars
  all_goals simp [R, W, Conflict] at hc
  all_goals omega))

/-! ## sdpa_decode_native_rope.comp, 32-lane (`apple`) path after #2481

256 threads, eight 32-lane subgroups. Each block is the code between two
barrier() calls; `blocks` lists them in shader order. #2481 replaced four
`s_tree[0]`/`s_qrow[0]` write + barrier + read round trips with collectives
that every subgroup runs, so `normApply`, `maxApply` and `total` now read a
shared array in every subgroup, not just subgroup 0. -/
namespace Sdpa

/-- Keys of `for (index = thread; index < key_end; index += 256u)`. -/
def own (keys t : Nat) : List Nat := (List.range keys).filter (· % 256 == t)

/-- Subgroup leaders publish their partial (rope_norm_row and the row max). -/
def publish (pre : Nat → List Acc) : Block :=
  { prog := seqs [.acc pre, .sub, when (fun t => t % 32 == 0) fun t => [W .parts (t / 32)]] }

/-- rope_norm_row: subgroupAdd(squared), then leaders write s_parts. -/
def normPublish : Block := publish fun _ => []

/-- Every subgroup reads s_parts[0..7] and replays the 8-way subgroupAdd. -/
def normApply : Block :=
  { prog := seqs [when (fun t => t % 32 < 8) (fun t => [R .parts (t % 32)]), .sub,
      .acc fun t => [W .rounded t]] }

def rawRow : Block := { prog := .acc fun t => [W .rounded t] }

def row (hasNorm : Bool) : List Block := if hasNorm then [normPublish, normApply] else [rawRow]

/-- Rope rotation of s_rounded into `dst` (s_qrow or s_krow). -/
def rotate (dst : Arr) (rh : Nat) : Block :=
  { prog := seqs [
      when (fun t => t < rh) fun t => [R .rounded t, R .rounded (t + rh), W dst t, W dst (t + rh)],
      when (fun t => 2 * rh ≤ t) fun t => [R .rounded t, W dst t]] }

/-- Leader K-cache store, then scores (s_krow read only for the last key). -/
def scores (keys : Nat) : Block :=
  { prog := .acc fun t => R .krow t :: (own keys t).flatMap fun k =>
      (List.range 256).map (R .qrow) ++ (List.range 256).map (R .krow) ++ [W .stream k] }

def maxPublish (keys : Nat) : Block := publish fun t => (own keys t).map (R .stream)

/-- Row max from s_parts in every subgroup, then the per-lane exp-sum into s_qrow. -/
def maxApply (keys : Nat) : Block :=
  { prog := seqs [when (fun t => t % 32 < 8) (fun t => [R .parts (t % 32)]), .sub,
      .acc fun t => (own keys t).map (R .stream) ++ [W .qrow t]] }

/-- One shared level of the exp-sum tree. -/
def level (s : Nat) : Block :=
  { prog := when (fun t => t < s) fun t => [R .qrow t, R .qrow (t + s), W .qrow t] }

/-- Every subgroup loads s_qrow[0..31], five shuffles and a broadcast (the
    guarded adds touch no shared memory), then probs in place. -/
def total (keys : Nat) : Block :=
  { prog := seqs [.acc (fun t => [R .qrow (t % 32)]), .sub, .sub, .sub, .sub, .sub, .sub,
      .acc fun t => (own keys t).flatMap fun k => [R .stream k, W .stream k]] }

def output (keys : Nat) : Block := { prog := .acc fun _ => (List.range keys).map (R .stream) }

def blocks (hasNorm : Bool) (rh keys : Nat) : List Block :=
  row hasNorm ++ [rotate .qrow rh] ++ row hasNorm ++
    [rotate .krow rh, scores keys, maxPublish keys, maxApply keys,
     level 128, level 64, level 32, total keys, output keys]

/-- `if (head >= heads || k_len == 0u) return;` is workgroup-uniform. -/
def kernel (live hasNorm : Bool) (rh keys : Nat) : Prog :=
  .ite (fun _ => live) (phases (blocks hasNorm rh keys)) .skip

theorem publish_race_free (pre : Nat → List Acc)
    (h : ∀ i x, x ∈ pre i → x.arr = .stream ∧ x.write = false) :
    BlockRaceFree 256 (publish pre) := by
  intro i j hi hj hne x hx y hy hc
  simp [publish, Prog.accs, seqs, when] at hx hy
  obtain ⟨ha, hidx, hw⟩ := hc
  rcases hx with hx | ⟨hx0, rfl⟩ <;> rcases hy with hy | ⟨hy0, rfl⟩
  · have := h i x hx; have := h j y hy; simp_all
  · have := h i x hx; simp_all [W]
  · have := h j y hy; simp_all [W]
  · simp [W] at *; omega

theorem own_reads (keys i : Nat) : ∀ x ∈ (own keys i).map (R .stream),
    x.arr = .stream ∧ x.write = false := by
  intro x hx
  simp only [List.mem_map] at hx
  obtain ⟨_, _, rfl⟩ := hx
  exact ⟨rfl, rfl⟩

theorem blocks_race_free (hasNorm : Bool) (rh keys : Nat) :
    ∀ b ∈ blocks hasNorm rh keys, BlockRaceFree 256 b := by
  intro b hb
  cases hasNorm <;> simp [blocks, row] at hb <;> split_hyps <;> subst_vars <;>
  first
  | exact publish_race_free _ fun i x hx => by
      first | exact own_reads keys i x hx | simp at hx
  | race [normApply] | race [rawRow] | race [rotate] | race [scores, own]
  | race [maxApply, own] | race [level] | race [total, own] | race [output]

theorem race_free (live hasNorm : Bool) (rh keys : Nat) :
    RaceFree 256 (kernel live hasNorm rh keys) :=
  exit_race_free live (phases_race_free (blocks_race_free hasNorm rh keys))

theorem sync (live hasNorm : Bool) (rh keys : Nat) :
    Sync 256 32 (kernel live hasNorm rh keys) := by
  refine exit_sync live (phases_sync ?_)
  intro b hb
  cases hasNorm <;> simp [blocks, row] at hb <;> split_hyps <;> subst_vars <;>
  simp_all [Sync, seqs, when, publish, normPublish, normApply, rawRow, rotate, scores,
    maxPublish, maxApply, level, total, output, Prog.hasBar, Prog.hasSub]

theorem deadlock_free (live hasNorm : Bool) (rh keys : Nat) :
    DeadlockFree 256 (kernel live hasNorm rh keys) :=
  sync_deadlock_free (sync live hasNorm rh keys)

theorem converged (live hasNorm : Bool) (rh keys : Nat) :
    Converged 256 32 (kernel live hasNorm rh keys) :=
  sync_converged (sync live hasNorm rh keys)

/-- #2481's census: 13 barriers per dispatch with the norm (17 before), 11 without. -/
theorem barrier_census (hasNorm : Bool) (rh keys t : Nat) :
    (kernel true hasNorm rh keys).bars t = if hasNorm then 13 else 11 := by
  cases hasNorm <;> simp [kernel, Prog.bars, phases_bars, blocks, row]

/-! ### Counterexamples: the checks reject real mutations of this kernel -/

/-- Drop the barrier between the row-max publish and its read: thread 32
    (subgroup 1's leader) writes s_parts[1] while thread 1 reads it (RAW). -/
def missingBarrier (keys : Nat) : List Block :=
  (blocks true 128 keys).take 7 ++ [(maxPublish keys).join (maxApply keys)] ++
    (blocks true 128 keys).drop 9

theorem missing_barrier_races (keys : Nat) : ¬ RaceFree 256 (phases (missingBarrier keys)) :=
  racy (k := 7) (i := 32) (j := 1) (x := W .parts 1) (y := R .parts 1)
    (by simp [missingBarrier, blocks, row]) (by decide) (by decide) (by decide)
    (by simp [missingBarrier, blocks, row, Block.join, maxPublish, publish, maxApply,
      Prog.accs, seqs, when])
    (by simp [missingBarrier, blocks, row, Block.join, maxPublish, publish, maxApply,
      Prog.accs, seqs, when])
    ⟨rfl, rfl, .inl rfl⟩

/-- memoryBarrierShared() in place of that barrier orders nothing across threads. -/
theorem fence_is_not_a_barrier (keys : Nat) :
    ¬ BlockRaceFree 256 { prog := .seq (maxPublish keys).prog (.seq .fence (maxApply keys).prog) } :=
  fun h => h 32 1 (by decide) (by decide) (by decide) (W .parts 1)
    (by simp [maxPublish, publish, maxApply, Prog.accs, seqs, when]) (R .parts 1)
    (by simp [maxPublish, publish, maxApply, Prog.accs, seqs, when]) ⟨rfl, rfl, .inl rfl⟩

/-- The pre-#2481 shape with its barrier moved under `if (gl_SubgroupID == 0u)`:
    subgroup 0 waits at a barrier the other seven never reach. -/
def divergentBarrier : Prog :=
  .seq (maxPublish 256).prog (.ite (fun t => t / 32 == 0) (.seq .bar (maxApply 256).prog) .skip)

theorem divergent_barrier_deadlocks : ¬ DeadlockFree 256 divergentBarrier := by
  intro h
  have := h 0 32 (by decide) (by decide)
  simp [divergentBarrier, Prog.bars, bars_flat (maxPublish 256).flat,
    bars_flat (maxApply 256).flat] at this

theorem divergent_barrier_rejected : ¬ Sync 256 32 divergentBarrier :=
  fun h => divergent_barrier_deadlocks (sync_deadlock_free h)

/-- A shuffle moved under its `lane < 16` add guard: lanes 16..31 skip a
    collective that lanes 0..15 wait on. -/
def divergentShuffle : Prog := .ite (fun t => t % 32 < 16) .sub .skip

theorem divergent_shuffle_diverges : ¬ Converged 256 32 divergentShuffle := by
  intro h
  have := h 0 16 (by decide) (by decide) (by decide)
  simp [divergentShuffle, Prog.subs] at this

end Sdpa

/-! ## qmm_vec.comp shared tiles: SLOTS_PER_GROUP slots of LANES = 32 -/
namespace Qmm

/-- `(lane_in_slot & (2u * offset - 1u)) == 0u` is the `%` guard the model uses. -/
theorem mask_eq (x k : Nat) : x &&& (2 * 2 ^ k - 1) = x % (2 * 2 ^ k) := by
  rw [← Nat.pow_succ']; exact Nat.and_two_pow_sub_one_eq_mod x (k + 1)

/-- Q4_REDUCE without USE_SUBGROUP: the paired SwiGLU epilogue runs it for the
    gate, then the up row, with no barrier between the gate read and the up
    store; every thread touches only reduce_scratch[lane] there. -/
def publish : Block := { prog := .acc fun t => [W .scratch t] }

def level (o : Nat) : Block :=
  { prog := when (fun t => t % 32 % (2 * o) == 0) fun t => [R .scratch t, R .scratch (t + o),
      W .scratch t] }

def handoff : Block := { prog := .acc fun t => [R .scratch t, W .scratch t] }
def final : Block := { prog := .acc fun t => [R .scratch t] }

def tree : List Block := [level 1, level 2, level 4, level 8, level 16]

def reduce (paired : Bool) : List Block :=
  [publish] ++ tree ++ (if paired then [handoff] ++ tree else []) ++ [final]

theorem tree_race_free (slots : Nat) : ∀ b ∈ tree, BlockRaceFree (slots * 32) b := by
  intro b hb
  simp [tree] at hb
  split_hyps <;> subst_vars <;> race [level]

theorem reduce_race_free (slots : Nat) (paired : Bool) :
    RaceFree (slots * 32) (phases (reduce paired)) := by
  apply phases_race_free
  intro b hb
  cases paired <;> simp [reduce] at hb <;> split_hyps <;> subst_vars <;>
  first
  | exact tree_race_free slots _ ‹_›
  | race [publish] | race [handoff] | race [final]

theorem reduce_sync (slots : Nat) (paired : Bool) :
    Sync (slots * 32) 32 (phases (reduce paired)) := by
  apply phases_sync
  intro b hb
  cases paired <;> simp [reduce, tree] at hb <;> split_hyps <;> subst_vars <;>
  simp_all [Sync, when, publish, level, handoff, final, Prog.hasBar, Prog.hasSub]

/-- QMM_BATCH_XSTAGE (opt-in MLX_OMARCHY_QMV_B8_XSTAGE): 256 lanes stage a
    64-word x window of `batch` rows into s_xstage[buf] with one barrier per
    iteration. Element (row, word) is index row * 64 + word. -/
def stage (batch words w0 buf : Nat) : Prog :=
  .acc fun t => [0, 1].flatMap fun e =>
    if (2 * t + e) / 64 < batch ∧ w0 + (2 * t + e) % 64 < words
    then [W (.xstage buf) (2 * t + e)] else []

/-- Reads of the current window by an active slot; the `w < words_per_row`
    and `batch > BT` guards only remove reads and are dropped. -/
def reads (batch buf : Nat) : Nat → List Acc := fun t =>
  (List.range batch).flatMap fun bt =>
    [R (.xstage buf) (bt * 64 + 2 * (t % 32)), R (.xstage buf) (bt * 64 + 2 * (t % 32) + 1)]

/-- Iteration `i`: prefetch window i + 1 into the other buffer, read buffer i % 2. -/
def iter (batch words : Nat) (active : Nat → Bool) (i : Nat) : Block :=
  { prog := .seq
      (.ite (fun _ => 64 * (i + 1) < words) (stage batch words (64 * (i + 1)) ((i + 1) % 2)) .skip)
      (when active (reads batch (i % 2))) }

/-- Prologue stage, the loop, then the code after the last barrier (no s_xstage). -/
def xstage (batch words : Nat) (active : Nat → Bool) : List Block :=
  [{ prog := stage batch words 0 0 }] ++
    (List.range ((words + 63) / 64)).map (iter batch words active) ++ [{ prog := .skip }]

theorem xstage_race_free (batch words : Nat) (active : Nat → Bool) :
    RaceFree 256 (phases (xstage batch words active)) := by
  apply phases_race_free
  intro b hb
  simp only [xstage, List.mem_append, List.mem_singleton, List.mem_map, List.mem_range] at hb
  rcases hb with (rfl | ⟨k, -, rfl⟩) | rfl
  · race [stage]
  · race [iter, stage, reads]
  · intro i j _ _ _ x hx; simp [Prog.accs] at hx

/-- column_active differs per slot on a tail workgroup; the barrier sits outside it. -/
theorem xstage_sync (batch words : Nat) (active : Nat → Bool) :
    Sync 256 32 (phases (xstage batch words active)) := by
  apply phases_sync
  intro b hb
  simp only [xstage, List.mem_append, List.mem_singleton, List.mem_map, List.mem_range] at hb
  rcases hb with (rfl | ⟨k, -, rfl⟩) | rfl <;>
  simp [Sync, iter, stage, when, Prog.hasBar, Prog.hasSub]

/-! ### Counterexamples -/

/-- Single-buffered staging (prefetch into the buffer being read, still one
    barrier): thread 0 overwrites word 0 while slot 1 reads it (WAR). -/
def singleBuffer (batch words : Nat) (active : Nat → Bool) (i : Nat) : Block :=
  { prog := .seq (stage batch words (64 * (i + 1)) 0) (when active (reads batch 0)) }

theorem single_buffer_races : ¬ BlockRaceFree 256 (singleBuffer 1 128 (fun _ => true) 0) :=
  fun h => h 0 32 (by decide) (by decide) (by decide) (W (.xstage 0) 0)
    (by simp [singleBuffer, stage, Prog.accs, when, reads]) (R (.xstage 0) 0)
    (by simp [singleBuffer, stage, Prog.accs, when, reads]) ⟨rfl, rfl, .inl rfl⟩

/-- The barrier moved inside `if (column_active)` on a tail workgroup whose
    last slot is idle: slots 0..6 wait at a barrier slot 7 never reaches. -/
def barrierInActive : Prog :=
  .ite (fun t => t / 32 < 7) (.seq (.acc (reads 1 0)) .bar) .skip

theorem barrier_in_active_deadlocks : ¬ DeadlockFree 256 barrierInActive := by
  intro h
  have := h 0 224 (by decide) (by decide)
  simp [barrierInActive, Prog.bars] at this

end Qmm

end Barrier
