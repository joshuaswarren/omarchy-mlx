/- Semantic model of encoder.cpp and dep_tracker.h. Offsets are physical bytes
   after replay. Assumes valid windows and levels fitting the encoder's uint32_t.
   A wave boundary orders its predecessors; Vulkan execution is not axiomatized. -/
namespace Replay

structure Window where
  buf : Nat
  lo : Nat
  hi : Nat
  deriving DecidableEq

structure Access where
  window : Window
  write : Bool

abbrev Cmd := List Access

def touches (x y : Window) : Bool :=
  x.buf == y.buf && x.lo < y.hi && y.lo < x.hi

def dependent (x y : Access) : Bool :=
  touches x.window y.window && (x.write || y.write)

-- The reverse sweep in WaveRangeLevels::max_overlap may skip every earlier start.
theorem sweep_stop (q r : Window) (start longest : Nat)
    (earlier : r.lo ≤ start) (bounded : r.hi - r.lo ≤ longest)
    (before : start ≤ q.lo) (stop : longest ≤ q.lo - start) :
    touches r q = false := by
  have h : ¬ q.lo < r.hi := by omega
  simp [touches, h]

-- Extensional form of the two per-buffer indexes. Each older touching
-- writer counts for readers, and both older readers and writers for stores.
def level (c : Cmd) : List (Cmd × Nat) → Nat
  | [] => 0
  | (p, l) :: rest =>
    max (if p.any (fun a => c.any (dependent a)) then l + 1 else 0) (level c rest)

def schedule (past : List (Cmd × Nat)) : List Cmd → List (Cmd × Nat)
  | [] => []
  | c :: cs => let issued := (c, level c past); issued :: schedule (issued :: past) cs

theorem bound {past : List (Cmd × Nat)} {p c : Cmd} {l : Nat}
    (old : (p, l) ∈ past) (edge : p.any (fun a => c.any (dependent a)) = true) :
    l < level c past := by
  induction past with
  | nil => simp at old
  | cons x xs ih =>
    obtain ⟨a, k⟩ := x
    rcases List.mem_cons.mp old with eq | mem
    · cases eq; simp [level, edge]; omega
    · rw [level]; exact Nat.lt_of_lt_of_le (ih mem) (Nat.le_max_right _ _)

/-- At any cut of the tape, including non-adjacent producers/consumers,
    no RAW, WAR or WAW pair can occupy one wave or be emitted in reverse. -/
theorem wave_order {past : List (Cmd × Nat)} {todo : List Cmd}
    {p c : Cmd} {l k : Nat} {x y : Access}
    (old : (p, l) ∈ past) (later : (c, k) ∈ schedule past todo)
    (px : x ∈ p) (cy : y ∈ c) (buf : x.window.buf = y.window.buf)
    (left : x.window.lo < y.window.hi) (right : y.window.lo < x.window.hi)
    (hazard : x.write = true ∨ y.write = true) : l < k := by
  induction todo generalizing past with
  | nil => simp [schedule] at later
  | cons a cs ih =>
    rw [schedule] at later
    rcases List.mem_cons.mp later with eq | mem
    · cases eq
      apply bound old
      exact List.any_eq_true.mpr ⟨x, px, List.any_eq_true.mpr ⟨y, cy, by
        simp [dependent, touches, buf, left, right, hazard]⟩⟩
    · exact ih (List.mem_cons_of_mem _ old) mem

-- Each leaf compares to the captured range, never a previous substitution.
def patch (key : Window) (live : Window) (pair : Window × Window) :=
  if key = pair.1 then pair.2 else live

theorem pinned_match (key live : Window) (changes : List (Window × Window))
    (absent : ∀ p ∈ changes, key ≠ p.1) :
    changes.foldl (patch key) live = live := by
  induction changes with
  | nil => rfl
  | cons p ps ih =>
    rw [List.foldl_cons, patch, ite_eq_right (absent p (by simp))]
    exact ih (fun q h => absent q (by simp [h]))

theorem rebind_once (key dst : Window) (pre post : List (Window × Window))
    (unique : ∀ p ∈ post, key ≠ p.1) :
    (pre ++ (key, dst) :: post).foldl (patch key) key = dst := by
  simp only [List.foldl_append, List.foldl_cons, patch, ite_true]
  exact pinned_match _ _ _ unique

-- Old replay matched the live slot twice. Both reads ended up on buffer 1.
def legacy (v : Nat) (p : Nat × Nat) := if v = p.1 then p.2 else v
example : [(1,2), (2,1)].foldl legacy 1 ≠ 2 := by decide

-- call_chain bounces a carried input if its consuming dispatch also
-- writes its buffer. Freshness is an allocator obligation, not a theorem
-- about handles manufactured by the driver.
def carry (held scratch : Window) (writes : List Window) :=
  if writes.any (fun w => w.buf == held.buf) then scratch else held

theorem bounce_disjoint (held scratch out : Window) (writes : List Window)
    (fresh : ∀ w ∈ writes, scratch.buf ≠ w.buf) (mem : out ∈ writes) :
    touches (carry held scratch writes) out = false := by
  unfold carry
  split
  · simp [touches, fresh out mem]
  · rename_i no
    have h : held.buf ≠ out.buf := fun e => no (List.any_eq_true.mpr ⟨out, mem, by simp [e]⟩)
    simp [touches, h]

-- allocator.cpp: immediate recycling is strict; quarantine release uses
-- the cleanup watermark (inclusive). Zero denotes never submitted.
def quarantine (transfer alive : Bool) (gen pending drained : Nat) : Bool :=
  (transfer || gen != 0) && (transfer || gen == pending || !alive || gen >= drained)

theorem no_live_reuse (transfer alive : Bool) (gen pending drained : Nat)
    (pendingNonzero : pending > 0) (reuse : quarantine transfer alive gen pending drained = false) :
    transfer = false ∧ gen ≠ pending ∧ (gen = 0 ∨ gen < drained) := by
  cases transfer <;> cases alive <;> simp [quarantine] at * <;> omega

def retained (transfer : Bool) (gen pending cleanup : Nat) : Bool :=
  transfer || gen > cleanup || gen == pending

theorem released_only_after_cleanup (transfer : Bool) (gen pending cleanup : Nat)
    (freed : retained transfer gen pending cleanup = false) :
    transfer = false ∧ gen ≤ cleanup ∧ gen ≠ pending := by
  simp [retained] at freed
  exact ⟨freed.1.1, freed.1.2, freed.2⟩

-- plan_write_sinks pins non-donated writes and subsequent reads. A
-- same-node read/write of this window is rejected before this step.
def sink (first n : Nat) (writer : Bool) (held caller : Window) :=
  if writer || n > first then held else caller

theorem scratch_isolated (first n : Nat) (writer : Bool) (held caller : Window)
    (privateBuf : held.buf ≠ caller.buf) (late : n > first ∨ writer = true) :
    touches (sink first n writer held caller) caller = false := by
  rcases late with h | h <;> simp [sink, touches, h, privateBuf]

end Replay
