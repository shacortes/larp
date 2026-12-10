//! Wide raw buffer loads (`LARP_MERGE_LOADS=1`, `emit::merge_loads`): the
//! single-dword `rawBufferLoad`s of a block that read dwords next to each
//! other through one handle become one load of up to four dwords.
//!
//! Every raw load goes out with its byte offset clamped
//! (`Shader::op`: `UMin(offset, 0x7fff_ffc0)`), and an offset through a
//! view from a table or the heap is first moved by the view's shift
//! (`Lower::shifted`: `offset + shift`, or `offset` where that sum wraps).
//! The host driver's compiler sees `min(select(.., a, a + s), C)` per
//! dword and cannot tell that two of them are 4 bytes apart, so each dword
//! is its own memory message.
//!
//! The pass is exact, like those of [`super::opt`], and merges only what it
//! can prove:
//!
//! - An offset is taken apart into a sum of values and a constant,
//!   `T + k` ([`Module::lin`]). A clamp is seen through only where the
//!   value under it cannot pass the clamp's constant, and a shift only
//!   where `offset + shift` cannot wrap, by an upper bound of each value
//!   ([`Module::upper`]: constants, masks, shifts, minima, selects, and
//!   what the host's own tables hold: a dword of the table of view shifts
//!   is 0, 4, 8, 12 or [`SHIFT_STRUCTURE`], and the offset of a view's
//!   bytes in the heap view, from a table's list, is below
//!   [`CONSTANTS_REACH`], which is what that constant is for). Then
//!   `T + k` is the very byte the load reads today, without any wrap, and
//!   it is at most the clamp's `0x7fff_ffc0`.
//! - Loads of one block through one handle with the same `T`, whose `k`
//!   lie within 12 bytes on a multiple of 4, read at most four dwords in a
//!   row from `T + k0`: one `rawBufferLoad` with the mask of that many
//!   dwords, whose component `j` reads byte `T + k0 + 4 j`, the byte the
//!   single load read. A raw load's components are bounded each on its
//!   own (a dword outside the view reads 0, the others their bytes), as
//!   the single loads were, so a run that straddles the view's end reads
//!   the same dwords.
//! - The wide load stands where the first of its loads stood, and the
//!   others must not have a store, an atomic or a barrier between them and
//!   it (in a program that stores to no buffer, anything may stand
//!   between).
//!
//! What it leaves alone: an offset whose non-constant part has no bound
//! that keeps `T + k` below the clamp (an offset or index the title
//! computes from data: `base + 4 k` may wrap past 2^32 there, and the
//! loads after the wrap read the view's first dwords today while those
//! before it read nothing, which one load of consecutive bytes cannot do);
//! a shift that is not the host's tables' (`Lower::view_shift`,
//! `Lower::listed_shift`); a constant offset so large that with the
//! largest shift it could pass the clamp (above 0xffc0 through a table's
//! view); loads in different blocks; loads of more than one dword.
//!
//! The two facts about the host's tables are the host's to keep
//! (`larp-gpu` `descriptor/host.rs`: `raw_window` and `write_shift`,
//! `heap_view`). A table that broke them would already read other bytes
//! than the console's; the merged loads would then read other bytes than
//! the single ones only where `offset + shift` passes the clamp or wraps
//! for some dwords of a run and not for others.

use super::opt::Effect;
use super::{Bin, Cast, Const, FxHashMap, Module, Op, Term, V, for_each_operand, pred};
use crate::emit::shader::{CONSTANTS_REACH, ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_TABLES};

/// The clamp of a raw byte offset (`Shader::op`): no merged load reads past it.
const MOST: u64 = 0x7fff_ffc0;
/// No bound known: any 32-bit value.
const ANY: u64 = u32::MAX as u64;
/// The most values an offset is the sum of.
const TERMS: usize = 8;

/// A single-dword load to merge: where it stands in its block, its
/// instruction, and the constant of its offset.
#[derive(Clone, Copy)]
struct Single {
    pos: usize,
    inst: u32,
    k: u32,
}

/// What loads of one group share: the stretch of the block between two
/// instructions with an effect, the function, the handle, the element
/// offset, the alignment, and the values of the offset.
type Key = (u32, u32, V, V, V, Vec<V>);

impl Module {
    /// Whether `v` is a dword of the host's own table `t<slot>` in
    /// `ROOT_CBV_SPACE` (`shader.rs` `SLOT_SHIFTS`, `SLOT_TABLES`):
    /// component 0 of a raw load through that root view's handle, as a
    /// float's bits or as an integer.
    fn table_dword(&self, v: V, slot: u8) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            self.funcs[*f as usize].name.starts_with(name).then_some(&args[..])
        };
        let read = || -> Option<bool> {
            let V::Inst(e) = v else { return None };
            let load = match self.insts[e as usize].op {
                Op::Extract(load, 0) => load,
                Op::Cast(Cast::Bitcast, V::Inst(x)) => match self.insts[x as usize].op {
                    Op::Extract(load, 0) => load,
                    _ => return None,
                },
                _ => return None,
            };
            let load = call(load, "dx.op.rawBufferLoad.")?;
            let annotated = call(*load.get(1)?, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let slot = u64::from(slot);
            Some(
                field(0)? == slot
                    && field(1)? == slot
                    && field(2)? == u64::from(ROOT_CBV_SPACE)
                    && field(3)? == 0,
            )
        };
        read().unwrap_or(false)
    }

    /// Whether `Select(c, t, _)` picks, in `t`, the byte at which a view's
    /// bytes begin in the heap view (`Lower::in_heap`): `t` is `x << 4`
    /// and `c` is `x >> 31 != 0`, of a word `x` of a table's list
    /// (`shader.rs` `SLOT_TABLES`, `BYTES_IN_HEAP`).
    fn heap_offset(&self, c: V, t: V) -> bool {
        let (V::Inst(c), V::Inst(t)) = (c, t) else {
            return false;
        };
        let Op::Bin(Bin::Shl, x, by) = self.insts[t as usize].op else {
            return false;
        };
        let Op::Cmp(pred::NE, V::Inst(flag), zero) = self.insts[c as usize].op else {
            return false;
        };
        let Op::Bin(Bin::LShr, word, top) = self.insts[flag as usize].op else {
            return false;
        };
        word == x
            && self.int_k(by) == Some((32, 4))
            && self.int_k(top) == Some((32, 31))
            && self.int_k(zero) == Some((32, 0))
            && self.table_dword(x, SLOT_TABLES)
    }

    /// A value no 32-bit integer `v` is ever above, as far as `depth`
    /// instructions tell ([`ANY`]: nothing known).
    fn upper(&self, v: V, depth: u32, memo: &mut FxHashMap<u32, u64>) -> u64 {
        if let Some((32, x)) = self.int_k(v) {
            return x;
        }
        let V::Inst(i) = v else { return ANY };
        if depth == 0 || self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return ANY;
        }
        if let Some(&u) = memo.get(&i) {
            return u;
        }
        let k = |x: V| match self.int_k(x) {
            Some((32, c)) => Some(c),
            _ => None,
        };
        let u = match &self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (ua, ub) = (self.upper(*a, depth - 1, memo), self.upper(*b, depth - 1, memo));
                match op {
                    Bin::And => ua.min(ub),
                    // (a sum or product past 2^32 may have wrapped to anything)
                    Bin::Add if ua + ub <= ANY => ua + ub,
                    Bin::Mul if ua.saturating_mul(ub) <= ANY => ua * ub,
                    Bin::LShr => match k(*b) {
                        Some(c) if c < 32 => ua >> c,
                        _ => ANY,
                    },
                    Bin::Shl => match k(*b) {
                        Some(c) if c < 32 && ua << c <= ANY => ua << c,
                        _ => ANY,
                    },
                    Bin::URem => match k(*b) {
                        Some(c) if c > 0 => ua.min(c - 1),
                        _ => ANY,
                    },
                    // No bit above the highest either may have.
                    Bin::Or | Bin::Xor => match ua.max(ub) {
                        0 => 0,
                        m => u64::MAX >> m.leading_zeros(),
                    },
                    _ => ANY,
                }
            }
            // Where a view's bytes begin in the heap view: inside that
            // view, which shows at most `CONSTANTS_REACH` bytes (`larp-gpu`
            // `descriptor/host.rs` `heap_view`: a list's word names bytes
            // the view shows whole).
            Op::Select(c, t, f) if self.heap_offset(*c, *t) => CONSTANTS_REACH.max(self.upper(*f, depth - 1, memo)),
            Op::Select(_, t, f) => self.upper(*t, depth - 1, memo).max(self.upper(*f, depth - 1, memo)),
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 => {
                let (ua, ub) = (self.upper(args[1], depth - 1, memo), self.upper(args[2], depth - 1, memo));
                // UMax 39, UMin 40.
                match self.int_k(args[0]) {
                    Some((32, 39)) => ua.max(ub),
                    Some((32, 40)) => ua.min(ub),
                    _ => ANY,
                }
            }
            // The host's table of view shifts holds 0, 4, 8, 12 or
            // `SHIFT_STRUCTURE` (`larp-gpu` `descriptor/host.rs`
            // `raw_window`, `rt::show`), read as a float's bits or as they are.
            Op::Cast(Cast::Bitcast, _) | Op::Extract(..) if self.table_dword(v, SLOT_SHIFTS) => {
                u64::from(SHIFT_STRUCTURE.max(12))
            }
            _ => ANY,
        };
        memo.insert(i, u);
        u
    }

    /// The most `terms + k` can be, as an integer (not modulo 2^32).
    fn most(&self, terms: &[V], k: u32, memo: &mut FxHashMap<u32, u64>) -> u64 {
        terms
            .iter()
            .map(|&t| self.upper(t, 6, memo))
            .fold(u64::from(k), u64::saturating_add)
    }

    /// `v` as a sum: the values to add and a constant, with
    /// `v == values + constant` modulo 2^32 whatever the values are. A
    /// clamp and a view's shift are seen through only where they provably
    /// do nothing (see the module's notes); anything else is one value.
    fn lin(&self, v: V, depth: u32, memo: &mut FxHashMap<u32, u64>) -> (Vec<V>, u32) {
        if let Some((32, x)) = self.int_k(v) {
            return (Vec::new(), x as u32);
        }
        let whole = (vec![v], 0);
        let V::Inst(i) = v else { return whole };
        if depth == 0 || self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return whole;
        }
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                let (mut terms, k) = self.lin(*a, depth - 1, memo);
                let (more, k2) = self.lin(*b, depth - 1, memo);
                terms.extend(more);
                if terms.len() > TERMS {
                    return whole;
                }
                (terms, k.wrapping_add(k2))
            }
            // `UMin(x, c)` is `x` where `x` cannot pass `c`.
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]) == Some((32, 40)) =>
            {
                let (x, c) = match (self.int_k(args[1]), self.int_k(args[2])) {
                    (_, Some((32, c))) => (args[1], c),
                    (Some((32, c)), _) => (args[2], c),
                    _ => return whole,
                };
                let (terms, k) = self.lin(x, depth - 1, memo);
                if self.most(&terms, k, memo) <= c { (terms, k) } else { whole }
            }
            // `Lower::shifted`: `biased = off + shift; biased < shift ? off
            // : biased` is `off + shift` where that sum cannot wrap.
            Op::Select(wrapped, off, biased) => {
                let (V::Inst(w), V::Inst(s)) = (*wrapped, *biased) else {
                    return whole;
                };
                let Op::Cmp(pred::IULT, x, shift) = self.insts[w as usize].op else {
                    return whole;
                };
                let Op::Bin(Bin::Add, p, q) = self.insts[s as usize].op else {
                    return whole;
                };
                if x != *biased || !((p == *off && q == shift) || (p == shift && q == *off)) {
                    return whole;
                }
                let (mut terms, k) = self.lin(*off, depth - 1, memo);
                let (more, k2) = self.lin(shift, depth - 1, memo);
                let sum = self.most(&terms, k, memo).saturating_add(self.most(&more, k2, memo));
                terms.extend(more);
                if sum > ANY || terms.len() > TERMS {
                    return whole;
                }
                // (No wrap: the sum of the constants is their sum.)
                (terms, k + k2)
            }
            _ => whole,
        }
    }

    /// Merges single-dword raw loads into wide ones (see the module's
    /// notes). Returns whether any was merged; the loads left without a
    /// reader are taken out of their blocks, what computed their offsets
    /// is left for [`super::opt::DEAD`].
    pub(crate) fn widen_loads(&mut self) -> bool {
        let effects = self.effects();
        // Nothing the program does changes a buffer: a load may move over
        // anything in its block.
        let frozen = !self.stores_to_buffers();
        let raw: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rawBufferLoad."))
            .collect();
        if !raw.iter().any(|&r| r) {
            return false;
        }
        // The values something reads other than as component 0.
        let mut other = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(_), 0) => {}
                    op => for_each_operand(op, |v| {
                        if let V::Inst(a) = v {
                            other[a as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                other[c as usize] = true;
            }
        }
        let i32t = self.int(32);
        let mut memo: FxHashMap<u32, u64> = FxHashMap::default();
        // A merged load: the wide load that reads its dword, and the component.
        let mut wide: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
        let mut gone = vec![false; self.insts.len()];
        for b in 0..self.blocks.len() {
            // The groups in the order their first loads stand (a map's
            // order is not kept from run to run of the build).
            let mut groups: Vec<Vec<Single>> = Vec::new();
            let mut by_key: FxHashMap<Key, usize> = FxHashMap::default();
            let mut stretch = 0u32;
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                if !frozen && self.class(&effects, i) == Effect::Writes {
                    stretch += 1;
                    continue;
                }
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                // (opcode, handle, offset, element offset, mask, alignment)
                if !raw[*f as usize]
                    || args.len() != 6
                    || other[i as usize]
                    || self.int_k(args[0]) != Some((32, 139))
                    || self.int_k(args[4]) != Some((8, 1))
                {
                    continue;
                }
                let (mut terms, k) = self.lin(args[2], 8, &mut memo);
                if self.most(&terms, k, &mut memo) > MOST {
                    continue;
                }
                terms.sort_unstable();
                let key = (stretch, *f, args[1], args[3], args[5], terms);
                let g = *by_key.entry(key).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[g].push(Single { pos, inst: i, k });
            }
            // The sums to compute before a load: (its place, the instruction).
            let mut sums: Vec<(usize, u32)> = Vec::new();
            for mut group in groups {
                if group.len() < 2 {
                    continue;
                }
                group.sort_unstable_by_key(|s| (s.k, s.pos));
                let mut at = 0;
                while at < group.len() {
                    let k0 = group[at].k;
                    let mut end = at + 1;
                    while end < group.len() && group[end].k - k0 <= 12 && (group[end].k - k0).is_multiple_of(4) {
                        end += 1;
                    }
                    let run = &group[at..end];
                    at = end;
                    if run.len() < 2 {
                        continue;
                    }
                    let first = *run.iter().min_by_key(|s| s.pos).expect("a run of loads");
                    let dwords = (run[run.len() - 1].k - k0) / 4 + 1;
                    let mask = self.i8((1u8 << dwords) - 1);
                    let Op::Call(_, args) = &self.insts[first.inst as usize].op else {
                        unreachable!()
                    };
                    let mut offset = args[2];
                    if first.k != k0 {
                        // The first load's offset is `T + first.k` as it
                        // is, so the run's first byte is that less the
                        // difference of the constants.
                        let back = self.i32(k0.wrapping_sub(first.k));
                        let sum = self.insts.len() as u32;
                        self.insts.push(super::Inst {
                            ty: i32t,
                            op: Op::Bin(Bin::Add, offset, back),
                        });
                        gone.push(false);
                        sums.push((first.pos, sum));
                        offset = V::Inst(sum);
                    }
                    let Op::Call(_, args) = &mut self.insts[first.inst as usize].op else {
                        unreachable!()
                    };
                    args[2] = offset;
                    args[4] = mask;
                    for s in run {
                        wide.insert(s.inst, (first.inst, (s.k - k0) / 4));
                        gone[s.inst as usize] = s.inst != first.inst;
                    }
                }
            }
            if sums.is_empty() && !self.blocks[b].body.iter().any(|&i| gone[i as usize]) {
                continue;
            }
            sums.sort_unstable();
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len() + sums.len());
            let mut next = sums.iter().peekable();
            for (pos, i) in body.into_iter().enumerate() {
                while let Some(&&(_, sum)) = next.peek().filter(|s| s.0 == pos) {
                    kept.push(sum);
                    next.next();
                }
                if !gone[i as usize] {
                    kept.push(i);
                }
            }
            self.blocks[b].body = kept;
        }
        if wide.is_empty() {
            return false;
        }
        // Every reader of a merged load's dword reads the wide load's component.
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Extract(V::Inst(a), 0) = insts[i as usize].op
                    && let Some(&(load, component)) = wide.get(&a)
                {
                    insts[i as usize].op = Op::Extract(V::Inst(load), component);
                }
            }
        }
        true
    }
}
