//! Tests of `wide.rs` (`LARP_MERGE_LOADS`): which single-dword raw loads
//! become one, and that the program reads the same dwords after as before,
//! by running both forms over model buffers whose every dword is bounded on
//! its own, as a raw view's are.

use std::collections::HashMap;

use super::{Attr, Bin, Cast, Const, Module, Op, V, pred};
use crate::emit::shader::{BYTES_IN_HEAP, CONSTANTS_REACH, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_TABLES, Shader};

/// The clamp of a raw byte offset (`Shader::op`).
const C: u32 = 0x7fff_ffc0;
/// The root views of the test programs: the title's bytes, and where the
/// program stores what it read.
const DATA: u8 = 0;
const OUT: u8 = 1;

/// What a test program runs over.
#[derive(Clone)]
struct Env {
    /// The dwords of the view `t<DATA>`; a dword past them reads 0.
    data: Vec<u32>,
    /// The dword every slot of the host's table of view shifts holds.
    shift: u32,
    /// The dword every word of the host's lists of table entries holds.
    word: u32,
    /// What `threadId` gives, by component (values the title computes).
    inputs: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Val {
    Int(u32),
    Dwords([u32; 4]),
    /// A root view, by its register.
    View(u32),
}

/// Runs the entry block; gives the dwords the program stored, in order.
fn run(m: &Module, env: &Env) -> Vec<u32> {
    let mut vals: HashMap<u32, Val> = HashMap::new();
    let mut stored = Vec::new();
    let konst = |v: V| match v {
        V::Const(c) => match &m.consts[c as usize].1 {
            Const::Int(x) => Some(*x as u32),
            Const::Undef => Some(0),
            _ => None,
        },
        _ => None,
    };
    for &i in &m.blocks[0].body {
        let get = |v: V| match v {
            V::Inst(a) => vals[&a],
            _ => Val::Int(konst(v).expect("a scalar constant")),
        };
        let int = |v: V| match get(v) {
            Val::Int(x) => x,
            other => panic!("an integer, not {other:?}"),
        };
        let val = match &m.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (a, b) = (int(*a), int(*b));
                Val::Int(match op {
                    Bin::Add => a.wrapping_add(b),
                    Bin::And => a & b,
                    Bin::Shl => a << b,
                    Bin::LShr => a >> b,
                    other => panic!("{other:?}"),
                })
            }
            Op::Cmp(p, a, b) => Val::Int(u32::from(match *p {
                pred::IULT => int(*a) < int(*b),
                pred::NE => int(*a) != int(*b),
                other => panic!("compare {other}"),
            })),
            Op::Select(c, t, f) => {
                if int(*c) != 0 {
                    get(*t)
                } else {
                    get(*f)
                }
            }
            Op::Cast(Cast::Bitcast, x) => get(*x),
            Op::Extract(agg, n) => match get(*agg) {
                Val::Dwords(d) => Val::Int(d[*n as usize]),
                other => panic!("a load's result, not {other:?}"),
            },
            Op::Call(f, args) => {
                let name = m.funcs[*f as usize].name.strip_prefix("dx.op.").expect("a dx.op");
                match name {
                    "createHandleFromBinding" => {
                        let V::Const(bind) = args[1] else { panic!() };
                        let Const::Aggregate(fields) = &m.consts[bind as usize].1 else {
                            panic!()
                        };
                        Val::View(konst(V::Const(fields[0])).expect("a register"))
                    }
                    "annotateHandle" => get(args[1]),
                    "threadId.i32" => Val::Int(env.inputs[int(args[1]) as usize]),
                    "binary.i32" => {
                        let (a, b) = (int(args[1]), int(args[2]));
                        Val::Int(match int(args[0]) {
                            39 => a.max(b),
                            40 => a.min(b),
                            other => panic!("binary {other}"),
                        })
                    }
                    "rawBufferLoad.f32" => {
                        let Val::View(view) = get(args[1]) else { panic!() };
                        let (at, mask) = (u64::from(int(args[2])), int(args[4]));
                        let mut out = [0; 4];
                        for (j, x) in out.iter_mut().enumerate() {
                            if mask >> j & 1 == 0 {
                                // Not read: a value nothing may depend on.
                                *x = 0xDEAD_0000 | j as u32;
                                continue;
                            }
                            let byte = at + 4 * j as u64;
                            assert!(byte.is_multiple_of(4), "a dword's byte");
                            *x = if view == u32::from(SLOT_SHIFTS) {
                                env.shift
                            } else if view == u32::from(SLOT_TABLES) {
                                env.word
                            } else {
                                // Each dword bounded on its own.
                                env.data.get((byte / 4) as usize).copied().unwrap_or(0)
                            };
                        }
                        Val::Dwords(out)
                    }
                    "rawBufferStore.i32" => {
                        stored.extend(args[4..8].iter().map(|&v| int(v)));
                        Val::Int(0)
                    }
                    other => panic!("{other}"),
                }
            }
            other => panic!("{other:?}"),
        };
        vals.insert(i, val);
    }
    stored
}

/// The masks of the raw loads through the title's view, in block order.
fn masks(m: &Module, data: V) -> Vec<u8> {
    m.blocks[0]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" && args[1] == data => {
                Some(m.int_k(args[4]).expect("a mask").1 as u8)
            }
            _ => None,
        })
        .collect()
}

/// What the test programs are written with.
struct Kit {
    s: Shader,
    data: V,
    /// The dwords read, to store at the end.
    read: Vec<V>,
}

impl Kit {
    fn new() -> Self {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let data = s.root_srv_handle(DATA);
        Kit { s, data, read: Vec::new() }
    }

    fn k(&mut self, x: u32) -> V {
        self.s.m.i32(x)
    }

    /// A value the title computes: any 32 bits.
    fn input(&mut self, n: u32) -> V {
        let (b, i32t) = (self.s.entry, self.s.t.i32);
        let n = self.k(n);
        self.s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[n])
    }

    /// A dword of the host's table of view shifts (`Lower::shift_at`).
    fn shift(&mut self) -> V {
        let h = self.s.root_srv_handle(SLOT_SHIFTS);
        let slot = self.k(8);
        self.dword(h, slot)
    }

    /// The shift of a view read through a table's list
    /// (`Lower::listed_shift`): where the list's word says so, the byte
    /// at which the view's bytes begin in the heap view (`Lower::in_heap`).
    fn listed_shift(&mut self) -> V {
        let b = self.s.entry;
        let h = self.s.root_srv_handle(SLOT_TABLES);
        let at = self.k(40);
        let word = self.dword(h, at);
        let (zero, top, four) = (self.k(0), self.k(31), self.k(4));
        let flag = self.s.m.bin(b, Bin::LShr, word, top);
        let in_heap = self.s.m.cmp(b, pred::NE, flag, zero);
        let offset = self.s.m.bin(b, Bin::Shl, word, four);
        let shift = self.shift();
        self.s.m.select(b, in_heap, offset, shift)
    }

    /// `Lower::shifted`.
    fn shifted(&mut self, off: V, shift: V) -> V {
        let b = self.s.entry;
        let biased = self.s.m.bin(b, Bin::Add, off, shift);
        let wrapped = self.s.m.cmp(b, pred::IULT, biased, shift);
        self.s.m.select(b, wrapped, off, biased)
    }

    /// One dword at `at`, as the lowering reads it (clamped by `Shader::op`).
    fn dword(&mut self, h: V, at: V) -> V {
        let b = self.s.entry;
        let (u, mask, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(1), self.s.m.i32(4));
        let r = self.s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[h, at, u, mask, al]);
        let x = self.s.m.extract(b, r, 0);
        self.s.m.cast(b, Cast::Bitcast, x, self.s.t.i32)
    }

    /// Reads the title's dword at `at` and keeps it for [`Self::done`].
    fn read(&mut self, at: V) {
        let x = self.dword(self.data, at);
        self.read.push(x);
    }

    /// Stores `vals` (a store stands between what is read before and after).
    fn store(&mut self, vals: &[V]) {
        let b = self.s.entry;
        let h = self.s.root_uav_handle(OUT);
        let (u, zero, al, void) = (self.s.m.undef(self.s.t.i32), self.k(0), self.k(4), self.s.t.void);
        for four in vals.chunks(4) {
            let mut args = vec![h, zero, u];
            args.extend(four);
            args.resize(7, zero);
            args.extend([self.s.m.i8(15), al]);
            self.s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
    }

    /// Stores every dword read.
    fn done(mut self) -> (Module, V) {
        self.end();
        (self.s.m, self.data)
    }

    fn end(&mut self) {
        let read = std::mem::take(&mut self.read);
        self.store(&read);
        self.s.m.terminate(self.s.entry, super::Term::Ret);
    }
}

/// Builds the program twice, merges the loads of one, runs both over each
/// environment and requires the same stored dwords. Gives the title's
/// loads' masks before and after.
fn check(build: impl Fn(&mut Kit), envs: &[Env]) -> (Vec<u8>, Vec<u8>) {
    let make = || {
        let mut k = Kit::new();
        build(&mut k);
        k.done()
    };
    let (plain, data) = make();
    let (mut merged, data2) = make();
    assert_eq!(data, data2);
    let changed = merged.widen_loads();
    let (before, after) = (masks(&plain, data), masks(&merged, data));
    assert_eq!(changed, before != after);
    for env in envs {
        let (a, b) = (run(&plain, env), run(&merged, env));
        assert!(!a.is_empty());
        assert_eq!(a, b, "shift {:#x}, {} dwords, inputs {:x?}", env.shift, env.data.len(), env.inputs);
    }
    // Still a module that can be written.
    merged.write();
    (before, after)
}

/// Environments over views of `lens` dwords (each dword its index, marked)
/// and the shifts the host's table holds, with `inputs`.
fn envs(lens: &[usize], inputs: &[[u32; 3]]) -> Vec<Env> {
    let mut all = Vec::new();
    for &len in lens {
        for shift in [0, 4, 8, 12, SHIFT_STRUCTURE] {
            for &inputs in inputs {
                let data = (0..len as u32).map(|i| 0xA500_0000 | i).collect();
                all.push(Env { data, shift, word: 0, inputs });
            }
        }
    }
    all
}

/// The view's sizes around the dwords at `byte`: none of them inside, some,
/// all, and more.
fn around(byte: u32) -> Vec<usize> {
    let d = (byte / 4) as usize;
    (d.saturating_sub(2)..d + 40).chain([0, 1]).collect()
}

#[test]
fn constant_offsets_through_a_shifted_view_become_one_load() {
    // Scalar loads of a constant buffer's dwords through a view from the
    // heap, out of order, as separate console instructions.
    let (before, after) = check(
        |k| {
            let shift = k.shift();
            for off in [1752, 1748, 1760, 1756] {
                let off = k.k(off);
                let at = k.shifted(off, shift);
                k.read(at);
            }
        },
        &envs(&around(1748), &[[0; 3]]),
    );
    assert_eq!(before, [1, 1, 1, 1]);
    assert_eq!(after, [15]);
}

#[test]
fn a_run_straddling_the_views_end_reads_the_same_dwords() {
    // Every size from before the run to after it: the dwords inside the
    // view read their bytes, those outside 0, in one load as in four.
    let (_, after) = check(
        |k| {
            for off in [64, 68, 72, 76] {
                let at = k.k(off);
                k.read(at);
            }
        },
        &envs(&(14..=22).collect::<Vec<_>>(), &[[0; 3]]),
    );
    assert_eq!(after, [15]);
}

#[test]
fn gaps_and_long_runs() {
    // Dwords 0 and 2 of a row: one load of three. Eight in a row: two of four.
    let (_, after) = check(
        |k| {
            for off in [16, 24] {
                let at = k.k(off);
                k.read(at);
            }
        },
        &envs(&around(16), &[[0; 3]]),
    );
    assert_eq!(after, [7]);
    let (before, after) = check(
        |k| {
            for n in 0..8 {
                let at = k.k(256 + 4 * n);
                k.read(at);
            }
        },
        &envs(&around(256), &[[0; 3]]),
    );
    assert_eq!(before, [1; 8]);
    assert_eq!(after, [15, 15]);
    // 16 bytes apart: not one load.
    let (_, after) = check(
        |k| {
            for off in [0, 16] {
                let at = k.k(off);
                k.read(at);
            }
        },
        &envs(&around(0), &[[0; 3]]),
    );
    assert_eq!(after, [1, 1]);
}

#[test]
fn the_clamp_boundary() {
    let far = &envs(&[0, 64], &[[0; 3]]);
    // Up to the clamp itself: the bytes read are the offsets as they are.
    let (_, after) = check(
        |k| {
            for off in [C - 4, C] {
                let at = k.k(off);
                k.read(at);
            }
        },
        far,
    );
    assert_eq!(after, [3]);
    // Past it: the second load reads at the clamp, not 4 bytes on. Left alone.
    let (_, after) = check(
        |k| {
            for off in [C, C + 4] {
                let at = k.k(off);
                k.read(at);
            }
        },
        far,
    );
    assert_eq!(after, [1, 1]);
    let (_, after) = check(
        |k| {
            for off in [C - 4, C + 4] {
                let at = k.k(off);
                k.read(at);
            }
        },
        far,
    );
    assert_eq!(after, [1, 1]);
    // Through a shift, the offsets must stay below the clamp with the most
    // the table can hold: 4 bytes too far is left alone, at it is merged.
    for (last, merged) in [(C - SHIFT_STRUCTURE, true), (C - SHIFT_STRUCTURE + 4, false)] {
        let (_, after) = check(
            |k| {
                let shift = k.shift();
                for off in [last - 4, last] {
                    let off = k.k(off);
                    let at = k.shifted(off, shift);
                    k.read(at);
                }
            },
            far,
        );
        assert_eq!(after, if merged { vec![3] } else { vec![1, 1] });
    }
    // Offsets that wrap with any shift (the console's "outside the view"):
    // left alone, and read as before.
    let (_, after) = check(
        |k| {
            let shift = k.shift();
            for off in [u32::MAX - 7, u32::MAX - 3] {
                let off = k.k(off);
                let at = k.shifted(off, shift);
                k.read(at);
            }
        },
        far,
    );
    assert_eq!(after, [1, 1]);
}

/// Inputs at and around every edge an offset computed from data can cross.
fn edges() -> Vec<[u32; 3]> {
    let mut all = Vec::new();
    for x in [0, 4, 8, 60, 64, 0xFFFC, 0x1_0000, C - 16, C - 12, C - 8, C - 4, C, C + 4, 0x8000_0000] {
        all.push([x, 0, 0]);
    }
    for back in (4..=80).step_by(4) {
        all.push([0u32.wrapping_sub(back), 0, 0]);
    }
    // And some others.
    let mut seed = 0x2545_F491u32;
    for _ in 0..64 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        all.push([seed & !3, seed >> 7, seed]);
    }
    all
}

#[test]
fn an_offset_from_data_without_a_bound_is_left_alone() {
    // `x + 0`, `x + 4`, ... with `x` anything: at `x = 2^32 - 4` the second
    // dword is the view's first, and the first is outside it. No one load
    // reads that, so the loads stay (and read as before, whatever `x`).
    let (_, after) = check(
        |k| {
            let x = k.input(0);
            for n in 0..4 {
                let four = k.k(4 * n);
                let at = k.s.m.bin(k.s.entry, Bin::Add, x, four);
                k.read(at);
            }
        },
        &envs(&[0, 3, 64], &edges()),
    );
    assert_eq!(after, [1, 1, 1, 1]);
    // The same through a shifted view.
    let (_, after) = check(
        |k| {
            let (x, shift) = (k.input(0), k.shift());
            for n in 0..2 {
                let four = k.k(4 * n);
                let off = k.s.m.bin(k.s.entry, Bin::Add, x, four);
                let at = k.shifted(off, shift);
                k.read(at);
            }
        },
        &envs(&[0, 3, 64], &edges()),
    );
    assert_eq!(after, [1, 1]);
}

#[test]
fn an_offset_from_data_with_a_bound_is_merged() {
    // An element of 16 bytes by a 16-bit index: at most 2^20, far below the clamp.
    let (before, after) = check(
        |k| {
            let b = k.s.entry;
            let (x, shift) = (k.input(0), k.shift());
            let (low, four) = (k.k(0xFFFF), k.k(4));
            let index = k.s.m.bin(b, Bin::And, x, low);
            let element = k.s.m.bin(b, Bin::Shl, index, four);
            for n in [3, 0, 2, 1] {
                let k4 = k.k(32 + 4 * n);
                let off = k.s.m.bin(b, Bin::Add, element, k4);
                let at = k.shifted(off, shift);
                k.read(at);
            }
        },
        &envs(&[0, 9, 10, 11, 12, 13, 64, 4096], &edges()),
    );
    assert_eq!(before, [1, 1, 1, 1]);
    assert_eq!(after, [15]);
    // A minimum with a constant bounds it too; a 31-bit mask does not
    // (the sum with the constants could pass the clamp).
    for (mask_bits, merged) in [(0x00FF_FFFCu32, true), (0x7FFF_FFFC, false)] {
        let (_, after) = check(
            |k| {
                let b = k.s.entry;
                let (x, m) = (k.input(0), k.k(mask_bits));
                let base = k.s.m.bin(b, Bin::And, x, m);
                for n in 0..2 {
                    let k4 = k.k(64 + 4 * n);
                    let at = k.s.m.bin(b, Bin::Add, base, k4);
                    k.read(at);
                }
            },
            &envs(&[0, 17, 64], &edges()),
        );
        assert_eq!(after, if merged { vec![3] } else { vec![1, 1] });
    }
}

#[test]
fn a_shift_from_anywhere_else_is_left_alone() {
    // A shift that is not the table's dword (a view whose bytes lie in the
    // heap view): `offset + shift` may wrap for one dword and not the next.
    let (_, after) = check(
        |k| {
            let shift = k.input(0);
            for off in [8, 12] {
                let off = k.k(off);
                let at = k.shifted(off, shift);
                k.read(at);
            }
        },
        &envs(&[0, 3, 64], &edges()),
    );
    assert_eq!(after, [1, 1]);
}

#[test]
fn a_view_whose_bytes_lie_in_the_heap_view() {
    // The shift is then the bytes' offset in the heap view, at most
    // `CONSTANTS_REACH`: constant offsets that stay below the clamp with
    // that are merged, those 4 bytes further are not.
    let reach = (CONSTANTS_REACH / 16) as u32;
    let mut all = Vec::new();
    for word in [0, 7, BYTES_IN_HEAP, BYTES_IN_HEAP | 1, BYTES_IN_HEAP | 0x1234, BYTES_IN_HEAP | (reach - 1), BYTES_IN_HEAP | reach] {
        for mut env in envs(&[0, 1, 440, 441, 442, 443, 444, 445, 500, 5000], &[[0; 3]]) {
            env.word = word;
            all.push(env);
        }
    }
    let most = (u64::from(C) - CONSTANTS_REACH) as u32;
    assert_eq!(most, 0xffc0);
    for (offsets, merged) in [
        ([1748u32, 1752, 1756, 1760], vec![15u8]),
        ([most - 12, most - 8, most - 4, most], vec![15]),
        // (The last would pass the clamp at the largest offset: it stays.)
        ([most - 8, most - 4, most, most + 4], vec![7, 1]),
    ] {
        let (before, after) = check(
            |k| {
                let shift = k.listed_shift();
                for off in offsets {
                    let off = k.k(off);
                    let at = k.shifted(off, shift);
                    k.read(at);
                }
            },
            &all,
        );
        assert_eq!(before, [1, 1, 1, 1]);
        assert_eq!(after, merged);
    }
}

#[test]
fn a_store_between_two_loads_keeps_them_apart() {
    let all = envs(&around(32), &[[0; 3]]);
    let (_, after) = check(
        |k| {
            let (a, b, c) = (k.k(32), k.k(36), k.k(40));
            k.read(a);
            k.read(b);
            let so_far = k.read.clone();
            k.store(&so_far);
            k.read(c);
        },
        &all,
    );
    assert_eq!(after, [3, 1]);
    // The second load moves up to the first, not over the store.
    let (_, after) = check(
        |k| {
            let (a, b, c, d) = (k.k(32), k.k(36), k.k(40), k.k(44));
            k.read(a);
            let so_far = k.read.clone();
            k.store(&so_far);
            k.read(d);
            k.read(c);
            k.read(b);
        },
        &all,
    );
    assert_eq!(after, [1, 7]);
}

#[test]
fn other_handles_wide_loads_and_other_readers_are_left_alone() {
    // Two views: each its own loads.
    let mut k = Kit::new();
    let other = k.s.root_srv_handle(7);
    let (a, b) = (k.k(0), k.k(4));
    k.read(a);
    let x = k.dword(other, b);
    k.read.push(x);
    let (mut m, data) = k.done();
    assert!(!m.widen_loads());
    assert_eq!(masks(&m, data), [1]);
    // A load of two dwords already, and a single one whose status is read.
    let mut k = Kit::new();
    let b = k.s.entry;
    let (at, u, mask, al) = (k.k(8), k.s.m.undef(k.s.t.i32), k.s.m.i8(3), k.k(4));
    let r = k.s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, k.s.t.res_ret, 139, &[k.data, at, u, mask, al]);
    let x = k.s.m.extract(b, r, 1);
    let x = k.s.m.cast(b, Cast::Bitcast, x, k.s.t.i32);
    k.read.push(x);
    let (at, one) = (k.k(4), k.s.m.i8(1));
    let r = k.s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, k.s.t.res_ret, 139, &[k.data, at, u, one, al]);
    let status = k.s.m.extract(b, r, 4);
    k.read.push(status);
    let at = k.k(0);
    k.read(at);
    let (mut m, data) = k.done();
    assert!(!m.widen_loads());
    assert_eq!(masks(&m, data), [3, 1, 1]);
}

#[test]
fn the_switch_off_changes_nothing_and_on_merges() {
    let build = |merge: Option<bool>| {
        let before = crate::emit::set_test_merge_loads(merge);
        let mut k = Kit::new();
        let shift = k.shift();
        for off in [1748, 1752, 1756, 1760] {
            let off = k.k(off);
            let at = k.shifted(off, shift);
            k.read(at);
        }
        k.end();
        let out = k.s.finish();
        crate::emit::set_test_merge_loads(before);
        out
    };
    let (unset, off, on) = (build(None), build(Some(false)), build(Some(true)));
    assert!(unset == off, "the switch unset is the switch off");
    assert!(off != on);
    assert!(on.len() < off.len(), "three loads and their offsets fewer");
    // Nothing to merge: the switch changes nothing.
    let build = |merge: Option<bool>| {
        let before = crate::emit::set_test_merge_loads(merge);
        let mut k = Kit::new();
        let x = k.input(0);
        for n in 0..2 {
            let four = k.k(4 * n);
            let at = k.s.m.bin(k.s.entry, Bin::Add, x, four);
            k.read(at);
        }
        k.end();
        let out = k.s.finish();
        crate::emit::set_test_merge_loads(before);
        out
    };
    assert!(build(Some(false)) == build(Some(true)));
}
