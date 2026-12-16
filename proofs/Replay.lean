/- Semantic model of encoder.cpp, dep_tracker.h and the call_chain loop in
   fused_chain.cpp. Offsets are physical bytes after replay. Assumes valid
   windows and levels fitting the encoder's uint32_t. A wave boundary orders
   its predecessors and so does a submission boundary; Vulkan execution is
   not axiomatized. -/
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

-- Some access of the earlier command conflicts with one of the later command.
def hazard (p c : Cmd) : Bool := p.any (fun a => c.any (dependent a))

-- Extensional form of the two per-buffer indexes. Each older touching
-- writer counts for readers, and both older readers and writers for stores.
def level (c : Cmd) : List (Cmd × Nat) → Nat
  | [] => 0
  | (p, l) :: rest => max (if hazard p c then l + 1 else 0) (level c rest)

def schedule (past : List (Cmd × Nat)) : List Cmd → List (Cmd × Nat)
  | [] => []
  | c :: cs => let issued := (c, level c past); issued :: schedule (issued :: past) cs

theorem bound {past : List (Cmd × Nat)} {p c : Cmd} {l : Nat}
    (old : (p, l) ∈ past) (edge : hazard p c = true) : l < level c past := by
  induction past with
  | nil => simp at old
  | cons x xs ih =>
    obtain ⟨a, k⟩ := x
    rcases List.mem_cons.mp old with eq | mem
    · cases eq; simp [level, edge]; omega
    · rw [level]; exact Nat.lt_of_lt_of_le (ih mem) (Nat.le_max_right _ _)

theorem later_above {past : List (Cmd × Nat)} {todo : List Cmd} {x y : Cmd × Nat}
    (old : x ∈ past) (later : y ∈ schedule past todo)
    (edge : hazard x.1 y.1 = true) : x.2 < y.2 := by
  induction todo generalizing past with
  | nil => simp [schedule] at later
  | cons a cs ih =>
    rw [schedule] at later
    rcases List.mem_cons.mp later with eq | mem
    · subst eq; exact bound old edge
    · exact ih (List.mem_cons_of_mem _ old) mem

/-- At any cut of the tape, including non-adjacent producers/consumers,
    no RAW, WAR or WAW pair can occupy one wave or be emitted in reverse. -/
theorem wave_order {past : List (Cmd × Nat)} {todo : List Cmd}
    {p c : Cmd} {l k : Nat} {x y : Access}
    (old : (p, l) ∈ past) (later : (c, k) ∈ schedule past todo)
    (px : x ∈ p) (cy : y ∈ c) (buf : x.window.buf = y.window.buf)
    (left : x.window.lo < y.window.hi) (right : y.window.lo < x.window.hi)
    (conflict : x.write = true ∨ y.write = true) : l < k :=
  later_above old later (List.any_eq_true.mpr ⟨x, px, List.any_eq_true.mpr ⟨y, cy, by
    simp [dependent, touches, buf, left, right, conflict]⟩⟩)

-- Tape order within one emitted batch: a conflicting pair is always in increasing waves.
theorem schedule_pairwise (past : List (Cmd × Nat)) (todo : List Cmd) :
    (schedule past todo).Pairwise (fun x y => hazard x.1 y.1 = true → x.2 < y.2) := by
  induction todo generalizing past with
  | nil => exact List.Pairwise.nil
  | cons c cs ih =>
    rw [schedule]
    exact List.pairwise_cons.mpr
      ⟨fun y later edge => later_above (List.mem_cons_self) later edge, ih _⟩

theorem schedule_cmds (past : List (Cmd × Nat)) (todo : List Cmd) :
    (schedule past todo).map Prod.fst = todo := by
  induction todo generalizing past with
  | nil => rfl
  | cons c cs ih => simp [schedule, ih]

-- A wave assignment that keeps every conflicting pair in increasing waves.
def Respects : List (Cmd × Nat) → List (Cmd × Nat) → Prop
  | _, [] => True
  | past, (c, k) :: rest =>
    (∀ p l, (p, l) ∈ past → hazard p c = true → l < k) ∧ Respects ((c, k) :: past) rest

-- The same commands, with no wave deeper on the left.
def Below : List (Cmd × Nat) → List (Cmd × Nat) → Prop
  | [], [] => True
  | (c, l) :: xs, (d, k) :: ys => c = d ∧ l ≤ k ∧ Below xs ys
  | _, _ => False

def depth : List (Cmd × Nat) → Nat
  | [] => 0
  | (_, l) :: rest => max l (depth rest)

theorem greedy_respects (past : List (Cmd × Nat)) (todo : List Cmd) :
    Respects past (schedule past todo) := by
  induction todo generalizing past with
  | nil => trivial
  | cons c cs ih => exact ⟨fun _ _ old edge => bound old edge, ih _⟩

theorem level_le {c : Cmd} {k : Nat} {mine other : List (Cmd × Nat)}
    (below : Below mine other)
    (above : ∀ p l, (p, l) ∈ other → hazard p c = true → l < k) : level c mine ≤ k := by
  induction mine generalizing other with
  | nil => simp [level]
  | cons x xs ih =>
    obtain ⟨p, l⟩ := x
    cases other with
    | nil => exact below.elim
    | cons y ys =>
      obtain ⟨d, m⟩ := y
      obtain ⟨same, le, rest⟩ := below
      subst same
      rw [level]
      refine Nat.max_le.mpr ⟨?_, ih rest fun q n old => above q n (List.mem_cons_of_mem _ old)⟩
      split
      · rename_i edge
        have := above p m (List.mem_cons_self) edge
        omega
      · omega

/-- wave_levels_into is optimal: every command sits no deeper than in any
    other assignment that separates each conflicting pair. -/
theorem greedy_least (todo : List Cmd) (mine past other : List (Cmd × Nat))
    (below : Below mine past) (same : other.map Prod.fst = todo)
    (valid : Respects past other) : Below (schedule mine todo) other := by
  induction todo generalizing mine past other with
  | nil => cases other with
    | nil => trivial
    | cons _ _ => simp at same
  | cons c cs ih =>
    cases other with
    | nil => simp at same
    | cons y ys =>
      obtain ⟨d, k⟩ := y
      simp only [List.map_cons, List.cons.injEq] at same
      obtain ⟨head, tail⟩ := same
      subst head
      obtain ⟨above, rest⟩ := valid
      have le := level_le below above
      exact ⟨rfl, le, ih _ ((d, k) :: past) ys ⟨rfl, le, below⟩ tail rest⟩

theorem depth_mono {xs ys : List (Cmd × Nat)} (below : Below xs ys) : depth xs ≤ depth ys := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => exact Nat.le_refl _
    | cons _ _ => exact below.elim
  | cons x xs ih =>
    obtain ⟨c, l⟩ := x
    cases ys with
    | nil => exact below.elim
    | cons y ys =>
      obtain ⟨d, k⟩ := y
      obtain ⟨_, le, rest⟩ := below
      have := ih rest
      simp only [depth]
      omega

/-- emit_pending records one barrier per wave boundary. No assignment that
    separates the conflicting pairs of this tape needs fewer. -/
theorem fewest_waves (todo : List Cmd) (other : List (Cmd × Nat))
    (same : other.map Prod.fst = todo) (valid : Respects [] other) :
    depth (schedule [] todo) ≤ depth other :=
  depth_mono (greedy_least todo [] [] other trivial same valid)

theorem depth_bound {xs : List (Cmd × Nat)} {x : Cmd × Nat} (mem : x ∈ xs) : x.2 ≤ depth xs := by
  induction xs with
  | nil => simp at mem
  | cons y ys ih =>
    obtain ⟨c, l⟩ := y
    simp only [depth]
    rcases List.mem_cons.mp mem with eq | tail
    · subst eq; exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih tail) (Nat.le_max_right _ _)

-- call_chain with MLX_OMARCHY_CHAIN_MERGE=0 and no kick: emit_pending runs
-- once per copy inside one command buffer. The wave index restarts for each
-- copy, and the full barrier at the head of a later copy puts it after
-- every earlier wave.
def chained (base : Nat) : List (List Cmd) → List (Cmd × Nat)
  | [] => []
  | s :: ss =>
    (schedule [] s).map (fun x => (x.1, base + x.2)) ++
      chained (base + depth (schedule [] s) + 1) ss

theorem chained_floor {base : Nat} {segs : List (List Cmd)} {x : Cmd × Nat}
    (mem : x ∈ chained base segs) : base ≤ x.2 := by
  induction segs generalizing base with
  | nil => simp [chained] at mem
  | cons s ss ih =>
    rw [chained] at mem
    rcases List.mem_append.mp mem with here | later
    · obtain ⟨y, _, rfl⟩ := List.mem_map.mp here
      exact Nat.le_add_right _ _
    · have := ih later
      omega

/-- The head barrier alone orders chained copies: no evidence about the
    previous copy's ranges is needed at a mid-submission flush. -/
theorem chain_order (base : Nat) (segs : List (List Cmd)) :
    (chained base segs).Pairwise (fun x y => hazard x.1 y.1 = true → x.2 < y.2) := by
  induction segs generalizing base with
  | nil => exact List.Pairwise.nil
  | cons s ss ih =>
    rw [chained]
    refine List.pairwise_append.mpr ⟨?_, ih _, ?_⟩
    · refine List.pairwise_map.mpr ((schedule_pairwise [] s).imp ?_)
      intro x y inner edge
      exact Nat.add_lt_add_left (inner edge) base
    · intro x here y later _
      obtain ⟨z, mem, rfl⟩ := List.mem_map.mp here
      have := depth_bound mem
      have := chained_floor later
      show base + z.2 < y.2
      omega

-- A list in which every conflicting pair sits in increasing waves is an
-- assignment that Respects any earlier waves below all of its own.
theorem respects_of_pairwise {past xs : List (Cmd × Nat)}
    (pre : ∀ x ∈ past, ∀ y ∈ xs, hazard x.1 y.1 = true → x.2 < y.2)
    (pw : xs.Pairwise (fun x y => hazard x.1 y.1 = true → x.2 < y.2)) :
    Respects past xs := by
  induction xs generalizing past with
  | nil => trivial
  | cons y ys ih =>
    obtain ⟨c, k⟩ := y
    obtain ⟨head, tail⟩ := List.pairwise_cons.mp pw
    refine ⟨fun p l old edge => pre (p, l) old (c, k) List.mem_cons_self edge, ih ?_ tail⟩
    intro x mem z later edge
    rcases List.mem_cons.mp mem with eq | old
    · subst eq; exact head z later edge
    · exact pre x old z (List.mem_cons_of_mem _ later) edge

theorem chained_cmds (base : Nat) (segs : List (List Cmd)) :
    (chained base segs).map Prod.fst = segs.flatten := by
  induction segs generalizing base with
  | nil => rfl
  | cons s ss ih =>
    rw [chained, List.map_append, ih, List.map_map, List.flatten_cons]
    exact congrArg (· ++ ss.flatten) (schedule_cmds [] s)

-- call_chain with MLX_OMARCHY_CHAIN_MERGE (default): the copies between
-- two kicks stay buffered and one emit_pending schedules them as one tape.
theorem merged_order (segs : List (List Cmd)) :
    (schedule [] segs.flatten).Pairwise (fun x y => hazard x.1 y.1 = true → x.2 < y.2) :=
  schedule_pairwise [] segs.flatten

/-- The merged schedule never needs more wave boundaries than one schedule
    per copy with a head barrier between copies: those boundaries are one
    valid assignment of the same tape, and the greedy one is least. -/
theorem merged_fewest (segs : List (List Cmd)) :
    depth (schedule [] segs.flatten) ≤ depth (chained 0 segs) :=
  fewest_waves segs.flatten (chained 0 segs) (chained_cmds 0 segs)
    (respects_of_pairwise (by simp) (chain_order 0 segs))

-- Two copies that touch disjoint buffers. Per copy they take waves 0..3;
-- merged, the second copy shares the first copy's waves: 1 boundary, not 3.
example :
    let a : Cmd := [⟨⟨1, 0, 8⟩, true⟩]
    let b : Cmd := [⟨⟨1, 0, 8⟩, false⟩]
    let c : Cmd := [⟨⟨2, 0, 8⟩, true⟩]
    let d : Cmd := [⟨⟨2, 0, 8⟩, false⟩]
    (chained 0 [[a, b], [c, d]]).map Prod.snd = [0, 1, 2, 3] ∧
    (schedule [] [[a, b], [c, d]].flatten).map Prod.snd = [0, 1, 0, 1] := by
  decide

-- call_chain with an early kick: each segment is its own submission and
-- starts from an empty tracker. submit() makes each submission wait on the
-- previous completion value, so submissions execute in index order.
def kicked (n : Nat) : List (List Cmd) → List (Nat × Cmd × Nat)
  | [] => []
  | s :: ss => (schedule [] s).map (fun x => (n, x.1, x.2)) ++ kicked (n + 1) ss

theorem kicked_floor {n : Nat} {segs : List (List Cmd)} {x : Nat × Cmd × Nat}
    (mem : x ∈ kicked n segs) : n ≤ x.1 := by
  induction segs generalizing n with
  | nil => simp [kicked] at mem
  | cons s ss ih =>
    rw [kicked] at mem
    rcases List.mem_append.mp mem with here | later
    · obtain ⟨y, _, rfl⟩ := List.mem_map.mp here
      exact Nat.le_refl _
    · exact Nat.le_of_succ_le (ih later)

-- The kick drops and reorders nothing: the emitted commands are the tape.
theorem kicked_tape (n : Nat) (segs : List (List Cmd)) :
    (kicked n segs).map (fun x => x.2.1) = segs.flatten := by
  induction segs generalizing n with
  | nil => rfl
  | cons s ss ih =>
    rw [kicked, List.map_append, ih, List.map_map, List.flatten_cons]
    exact congrArg (· ++ ss.flatten) (schedule_cmds [] s)

/-- Every conflicting pair of the whole chained tape runs in tape order:
    in an earlier submission, or in an earlier wave of the same one. No
    barrier is recorded for a pair that a submission boundary separates. -/
theorem kick_order (n : Nat) (segs : List (List Cmd)) :
    (kicked n segs).Pairwise (fun x y =>
      hazard x.2.1 y.2.1 = true → x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2.2 < y.2.2)) := by
  induction segs generalizing n with
  | nil => exact List.Pairwise.nil
  | cons s ss ih =>
    rw [kicked]
    refine List.pairwise_append.mpr ⟨?_, ih _, ?_⟩
    · refine List.pairwise_map.mpr ((schedule_pairwise [] s).imp ?_)
      intro x y inner edge
      exact Or.inr ⟨rfl, inner edge⟩
    · intro x here y later _
      obtain ⟨z, _, rfl⟩ := List.mem_map.mp here
      exact Or.inl (kicked_floor later)

-- Two copies of write-then-read on one window. Unkicked, the second copy
-- starts at wave 2 behind its head barrier. Kicked, it starts at wave 0 of
-- submission 1: the boundary barrier is gone, the inner one stays.
example :
    let w : Cmd := [⟨⟨1, 0, 8⟩, true⟩]
    let r : Cmd := [⟨⟨1, 0, 8⟩, false⟩]
    (chained 0 [[w, r], [w, r]]).map Prod.snd = [0, 1, 2, 3] ∧
    (kicked 0 [[w, r], [w, r]]).map (fun x => (x.1, x.2.2)) = [(0, 0), (0, 1), (1, 0), (1, 1)] := by
  decide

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
