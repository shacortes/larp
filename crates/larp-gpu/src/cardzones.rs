//! Where the card's time goes: as zones in the profiler (builds that are
//! its client, `larp_tracy::ON`), and in any build with
//! `LARP_CARD_TIMES` set as sums by what ran, printed with the frame
//! line ([`report`]). Nothing otherwise.
//!
//! A host list recorded while a profiler is connected, or with the sums
//! on, takes a timestamp
//! of the card's clock at its start ([`START`]) and wherever the work
//! recorded into it becomes another kind ([`mark`]): draws into another set of targets, dispatches of
//! another program, work of the layer's own, the title's next render
//! phase ([`title_records`]). Each of these places ends the host's render
//! pass anyway, or follows a call that did. The list's close takes the last
//! one and copies them all into a buffer of the list's that stays mapped.
//!
//! Nothing waits for them. When the list's flight lands
//! ([`landed`], the thread that lands flights) the values are there, and
//! each stretch between two of them goes to the profiler as a zone on the
//! row of the host queue that ran the list, inside a zone for the title's
//! phase where one was named.
//!
//! What a zone's length is: the time between two timestamps on one queue.
//! The card runs both queues at once, so a zone holds whatever the other
//! queue's work took from it.
//! A list holds at most [`limit`] marks; what it records past them is in
//! the last zone.
//!
//! The layer's own lists, those no title list is recorded into, take
//! timestamps the same way ([`layer`]): each is one kind of work under a
//! name of its own, its first timestamp at its start, the last at its
//! close ([`layer_close`]). They are the sends ahead of a submission's
//! lists on the graphics queue (uploads into texture objects, the texture
//! events' uploads, readback objects' bytes,
//! card copies brought up to date, copies between card copies), and among
//! its lists on its queue the title's waits recorded again, the state
//! preludes, the copies back behind the lists, the compare of card copies,
//! and the present's copy. Their marks are kept on the thread that
//! prepares the submission ([`LAYERS`]) and go with its flight
//! ([`layers_sent`]), whose landing lands them in the order the queues ran
//! them ([`layers_landed`]). The time between two lists' zones on a queue
//! is the card idle, or lists that take no timestamps: the copy queue's
//! (below), the relay's fetch of card copies' pieces, which is no flight's,
//! and every list of a submission that was waited for at once, which lands
//! nothing.
//!
//! Frame generation's lists are no flight's either: with the sums on they
//! keep their marks themselves ([`OwnerLanded`]), and their owner lands each
//! once its fence says the list has run, when it next looks: at the title's
//! next present, before the next list it records, where its pacer wakes,
//! and when frame generation goes off. That is later than the flights
//! around it land, so a list that ran right before a report is summed in
//! the next one, and its time is in the time between lists of the first as
//! well: at most the lists of one of the title's frames.
//!
//! The copy queue's lists take none. Its timestamps are a query heap of
//! their own kind, and under vkd3d-proton the copy queue is the card's
//! transfer-only queue family where it has one (`device.c`,
//! `VKD3D_QUEUE_FAMILY_TRANSFER`), while the runtime resets and reads a
//! timestamp heap with `vkCmdResetQueryPool` and
//! `vkCmdCopyQueryPoolResults` in the list's own command buffer
//! (`command.c`, `d3d12_command_list_EndQuery`, `_ResolveQueryData`),
//! commands Vulkan allows on graphics and compute queues only. With them
//! on the copy queue's lists the card stopped at the third frame on the
//! NVIDIA driver. What the copy queue costs the host queues is in the time
//! their submissions stand behind a wait for it ([`behind`]).
//!
//! The sums (`LARP_CARD_TIMES`, [`times`]): each stretch between two
//! timestamps is added to its mark's name when the list lands, by queue, and
//! the frame line is followed by the heaviest forty. Two sums more the
//! marks of the dispatch class make ([`counted_dispatch`],
//! [`counted_title_barrier`]): the compute runs — consecutive compute
//! programs with nothing else between, a list's end splitting them — and
//! the marks by the dispatches they hold, a program dispatched again with
//! no mark between holding its repeats under one mark; both told with the
//! title's barrier calls inside them, and of them those that ask the
//! direct queue (`counted_title_barrier`), for the question how much of
//! the dispatch work could run beside the draws on a queue of the compute
//! kind, and how much the repeats ask of every dispatch. Dispatches go under
//! their program, and with the sums on so do draws, under their pipeline's
//! programs (not their set of targets, the profiler's coarser zones): a
//! timestamp wherever the draws change pipeline. Under vkd3d-proton that
//! does not end its render pass: a timestamp whose index the list has not
//! used yet is written inside the open pass, its reset moved to the list's
//! start (`d3d12_command_list_EndQuery`). A stretch runs to the
//! next mark, so it holds what the title recorded after the work it is
//! named for (clears, copies, barriers) and the layer's own work there.
//! The layer's upscaler is the exception: a mark behind it
//! ([`AFTER_UPSCALER`]) ends its stretch where its work ends.
//! Marks a full list could not take are counted ([`FULL`]): their work is
//! in the stretch of the list's last mark. With the sums on, the time
//! between the end of one list and the start of the next on a queue goes
//! there too ([`BETWEEN`], [`between`]): what no timestamp accounts for.
//! It is told apart by how the next list came to the queue ([`sending`]):
//! between two lists of one submission, which the queue had together;
//! before a submission's first list, the part before the submission was
//! sent, where the queue had nothing to run, and the part after, where it
//! had the list and did not begin it, by the waits the queue was told to
//! make ahead of the submission ([`behind`]: for the copy queue's fence,
//! the other queue's, the relay's fetch), with how long the submission
//! had been sent when the list ahead of it ended: one sent long before
//! did not stand for work that was sent just ahead of it. What else stands where the queue
//! had the list: lists that take no timestamps, the host's own step from
//! one list to the next, and the read-back of the list before, which is
//! behind its last timestamp. That last is measured: one
//! close in [`PROBE_EVERY`] reads its timestamps back twice with a
//! timestamp between, and the report scales what the first took.

use crate::host::HostList;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12GraphicsCommandList, ID3D12QueryHeap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// The mark at the start of a list ([`own`]): what the title records before
/// its first draw or dispatch there (clears, copies, barriers).
pub(crate) const START: &str = "list start, before a draw or dispatch";

/// The mark behind the layer's answer to the title's upscaler dispatch
/// ([`own`]; `crate::dlss`, `crate::fsr`): what the title records from
/// there to its next draw or dispatch (copies, clears, barriers), which
/// the stretches of the upscaler and of the layer's work with it would
/// hold otherwise.
pub(crate) const AFTER_UPSCALER: &str = "the title's work behind its upscaler dispatch";

/// Whether the card's time is summed by what ran (`LARP_CARD_TIMES` on, in
/// the switch words of `larp_core::switch`: `set LARP_CARD_TIMES=0 && ...`
/// stores `"0 "`, which is off).
pub(crate) fn times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_CARD_TIMES"))
}

/// Whether lists take timestamps at all in this run.
#[inline(always)]
fn on() -> bool {
    larp_tracy::ON || times()
}

/// Whether a draw is marked by its pipeline and not by its targets.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    times()
}

/// Marks a list keeps: one timestamp each and one at the close. By
/// pipeline a list marks far more often than for the profiler's zones.
fn limit() -> usize {
    if times() { 4095 } else { 255 }
}

/// Marks not taken since the last report because their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);

/// Frames presented since the last report: what the sums are divided by.
/// (The frame line's own count is of its last second only, and the line
/// and the report come every five.)
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// At each frame presented.
#[inline(always)]
pub(crate) fn frame() {
    if times() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// What the title is recording on this thread ([`title_records`]).
    static SCOPE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Says what the title records on this thread from here on (`None`:
/// nothing named), and what was said before: the name of a zone around
/// the work recorded meanwhile. For a hook around a stretch of the
/// title's recording, which puts back what it got.
pub fn title_records(what: Option<&'static str>) -> Option<&'static str> {
    SCOPE.replace(what)
}

/// The timestamps of a list and where they are read.
struct Stamps {
    heap: ID3D12QueryHeap,
    /// Room for the heap's timestamps twice: a close reads them back into
    /// the first half, and a close that measures the read-back
    /// ([`PROBE_EVERY`]) into the second half first.
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *const u64,
    /// The heap's timestamps: the bytes of half of `back`, over 8.
    count: u32,
}

/// A place in a list where its work became another kind.
struct Mark {
    scope: Option<&'static str>,
    name: Cow<'static, str>,
    /// The dispatches recorded under this mark of the dispatch class since
    /// it was taken ([`counted_dispatch`]): one program dispatched again
    /// with no mark between.
    dispatches: u32,
    /// The title's barrier calls recorded under this mark since it was
    /// taken ([`counted_title_barrier`]).
    barriers: u32,
    /// Of them those a list of the compute kind cannot record
    /// ([`counted_title_barrier`]): bit 0 a sync bit of the graphics
    /// stages, bit 1 a target, depth, resolve or shading-rate layout, bit
    /// 2 a generic-read layout (`crate::barriers` `layout_asks`). What the
    /// rest are, a compute run moved to one could record as it stands;
    /// where a mark holds one of these, the run is cut there: a stretch
    /// between two of them is what could move with nothing else asked of
    /// it ([`SUBS`]).
    asks: u8,
}

#[derive(Default)]
struct Marks {
    stamps: Option<Stamps>,
    /// Mark `i` is at timestamp `i`.
    marks: Vec<Mark>,
    /// Whether this recording takes timestamps: a profiler was connected
    /// at its first mark.
    on: bool,
    /// Timestamps the close copied out (0: none): one for each mark and
    /// the close's.
    closed: usize,
    /// The close measured its read-back ([`PROBE_EVERY`]): one more
    /// timestamp is behind those, taken after a read-back.
    probed: bool,
}

// SAFETY: the pointer is into a mapped buffer the struct owns.
unsafe impl Send for Marks {}

/// A host list's marks.
#[derive(Default)]
pub(crate) struct OnList {
    /// What the last mark was for (0: none since the reset).
    key: AtomicU64,
    marks: Mutex<Marks>,
}

impl OnList {
    fn marks(&self) -> std::sync::MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// For a list taken into use again.
    pub(crate) fn reset(&self) {
        if !on() {
            return;
        }
        self.key.store(0, Ordering::Relaxed);
        let mut m = self.marks();
        m.marks.clear();
        (m.on, m.closed, m.probed) = (false, 0, false);
    }
}

/// Discards any recorded marks on a list that is skipped without submission,
/// so `landed` does not read stale or unpopulated GPU timestamps for it.
pub(crate) fn discard(list: &HostList) {
    list.zones.reset();
}

/// A heap of `count` timestamps for a list and its read-back buffer: one
/// for each mark the list may take, the close's, and the one a close that
/// measures its read-back takes.
fn stamps(count: u32) -> Option<Stamps> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8 * 2,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some(Stamps { heap: heap?, back: back?, at: at.cast(), count })
}

/// Before work of kind `what` (not 0) is recorded into `list`: a mark
/// named by `name` if the last one was for another kind or under another
/// phase of the title's.
#[inline(always)]
pub(crate) fn mark(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    if !on() {
        return;
    }
    let scope = SCOPE.get();
    let key = (what ^ scope.map_or(0, |s| (s.as_ptr() as u64).rotate_left(32))) | 1;
    if list.zones.key.load(Ordering::Relaxed) != key {
        marked(&list.list, &list.zones, key, scope, name());
    }
}

/// [`mark`] for work of the layer's own, by its name.
#[inline(always)]
pub(crate) fn own(list: &HostList, name: &'static str) {
    mark(list, name.as_ptr() as u64, || Cow::Borrowed(name));
}

/// A dispatch was recorded under `list`'s last mark ([`mark`] took it, or
/// took none because the program was the same as the mark's): counted
/// there when the sums are on and the mark is of the dispatch class
/// ([`class`]). With the dispatches a mark holds the report tells the
/// compute runs ([`RUNS`]) and the programs dispatched again with no mark
/// between ([`AGAIN`]) from the work the marks alone show.
pub(crate) fn counted_dispatch(list: &HostList) {
    if !times() {
        return;
    }
    let mut m = list.zones.marks();
    if m.closed == 0
        && let Some(mark) = m.marks.last_mut()
        && class(mark.name.as_ref()) == 3
    {
        mark.dispatches += 1;
    }
}

/// A barrier or a wait the title asked for was recorded under `list`'s
/// last mark ([`crate::barriers`]'s `title_groups` and `sync_wait`):
/// counted there when the sums are on and the mark is of the dispatch
/// class. `asks`: what the call holds that a list of the compute kind
/// cannot record, a bit of [`Mark::asks`]; what a run with none of
/// those holds, a compute run moved to one could take along. What the layer's
/// own barriers ([`crate::barriers`] `wait`) are not counted: the layer
/// can leave them behind a compute run it moves. A run or a mark with
/// none of the title's inside it is the share its dispatches could move
/// to a queue of the compute kind with nothing else asked of it; one with
/// none the direct queue is asked of could take its barriers along;
/// where one is asked of, the run cut there and the stretch between two
/// of them measured apart ([`RUNS`], [`AGAIN`], [`SUBS`]).
pub(crate) fn counted_title_barrier(list: &HostList, asks: u8) {
    if !times() {
        return;
    }
    let mut m = list.zones.marks();
    if m.closed == 0
        && let Some(mark) = m.marks.last_mut()
        && class(mark.name.as_ref()) == 3
    {
        mark.barriers += 1;
        mark.asks |= asks;
    }
}

/// A mark of `zones`, the marks of `list`, open.
fn marked(
    list: &ID3D12GraphicsCommandList,
    zones: &OnList,
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
) {
    zones.key.store(key, Ordering::Relaxed);
    let mut m = zones.marks();
    if m.marks.is_empty() {
        m.on = times() || larp_tracy::connected();
        if m.on && m.stamps.is_none() {
            m.stamps = stamps(limit() as u32 + 2);
            m.on = m.stamps.is_some();
        }
    }
    if !m.on {
        return;
    }
    if m.marks.len() == limit() {
        FULL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let at = m.marks.len() as u32;
    if let Some(stamps) = &m.stamps {
        // SAFETY: an open list and its own heap.
        unsafe { list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
    }
    m.marks.push(Mark { scope, name, dispatches: 0, barriers: 0, asks: 0 });
}

/// At the close of `list`, behind everything recorded into it: the last
/// timestamp, and all of them into the list's buffer.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    close_on(&list.list, &list.zones);
}

/// [`close`] of `list`, whose marks are `zones`.
fn close_on(list: &ID3D12GraphicsCommandList, zones: &OnList) {
    let mut m = zones.marks();
    let count = m.marks.len() as u32;
    if !m.on || count == 0 {
        return;
    }
    let Some(stamps) = &m.stamps else {
        return;
    };
    // One close in so many measures what the read-back takes: the same
    // read-back first, into the buffer's second half, and a timestamp
    // behind it. The read-back that counts then takes that timestamp too.
    let probed = times() && PROBES.fetch_add(1, Ordering::Relaxed) % PROBE_EVERY == 0;
    // SAFETY: an open list, its own heap and read-back buffer.
    unsafe {
        list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
        if probed {
            let half = u64::from(stamps.count) * 8;
            list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &stamps.back, half);
            list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count + 1);
        }
        list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1 + u32::from(probed), &stamps.back, 0);
    }
    (m.closed, m.probed) = (count as usize + 1, probed);
}

/// A list's read-back of its timestamps is on the card behind its last
/// timestamp, in the time before the next list ([`between`]). One close in
/// this many measures it, on lists as they come.
const PROBE_EVERY: u64 = 8;

/// The closes since the start, for [`PROBE_EVERY`].
static PROBES: AtomicU64 = AtomicU64::new(0);

/// What the measured read-backs took since the last report, per host queue.
static READ_BACKS: [Mutex<Sum>; 2] = [const { Mutex::new(Sum { stretches: 0, ticks: 0, longest: 0 }) }; 2];

/// A list of the layer's own ([`layer`]), one recording of it: its one
/// mark, the host queue that runs it, and where among its submission's
/// lists it runs.
pub(crate) struct Layer {
    /// The list, for [`layer_close`] to find it by.
    list: usize,
    zones: OnList,
    queue: usize,
    /// Sent to the graphics queue at once, ahead of its submission's
    /// lists; else among them, on the submission's queue.
    ahead: bool,
    /// Among them: before the submission's title list of this place in
    /// the order they run (their number: behind all of them). Set by
    /// [`layers_before`].
    at: Option<usize>,
    /// Sent ahead: how it was sent, a submission of its own. Among the
    /// submission's lists, it is sent as they are.
    sent: Sending,
}

thread_local! {
    /// The layer's own lists recorded on this thread for the submission
    /// it prepares, in the order they were closed ([`layers_sent`] takes
    /// them).
    static LAYERS: RefCell<Vec<Layer>> = const { RefCell::new(Vec::new()) };
}

/// Layers whose runs were read, or will not be: their timestamps are
/// used again by the next [`layer`].
static SPARE: Mutex<Vec<Layer>> = Mutex::new(Vec::new());

/// At the start of `list`, a list of the layer's own, open and recorded
/// while a submission is prepared on this thread (or, the present's copy,
/// right before it): its first timestamp, under `name`. `ahead`: the list
/// goes to the graphics queue at once, ahead of the submission's lists;
/// else it runs among them. [`layer_close`] takes its last.
pub(crate) fn layer(list: &ID3D12GraphicsCommandList, ahead: bool, name: &'static str) {
    if !on() || !(times() || larp_tracy::connected()) {
        return;
    }
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let mut layer = match spare {
        Some(layer) => layer,
        None => {
            // One mark, the close's, and a measured read-back's.
            let Some(stamps) = stamps(3) else {
                return;
            };
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None, sent: Sending::default() }
        }
    };
    layer.zones.reset();
    (layer.list, layer.queue, layer.ahead, layer.at) = (list.as_raw() as usize, crate::queues::GRAPHICS, ahead, None);
    layer.sent = Sending::default();
    marked(list, &layer.zones, key(name), None, Cow::Borrowed(name));
    LAYERS.with(|l| l.borrow_mut().push(layer));
}

/// Before `list`, a list of the layer's own that [`layer`] began, is
/// closed: [`close`] for it.
pub(crate) fn layer_close(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    let at = list.as_raw() as usize;
    LAYERS.with(|layers| {
        if let Some(layer) = layers.borrow_mut().iter_mut().rev().find(|x| x.list == at && x.zones.marks().closed == 0) {
            close_on(list, &layer.zones);
            // (A send ahead goes to its queue right after its close.)
            if layer.ahead
                && times()
                && let Some(host) = crate::host::host()
            {
                layer.sent = Sending::now(host, crate::queues::GRAPHICS);
            }
        }
    });
}

/// What a mark of the layer's own work under `name` is told from the one
/// before it by ([`OnList::key`]).
fn key(name: &'static str) -> u64 {
    name.as_ptr() as u64 | 1
}

/// Marks a list its owner lands keeps ([`OwnerLanded`]): frame generation's
/// take two.
const OWNER_LANDED_MARKS: usize = 2;

/// The marks of a list of the layer's own that is no flight's (frame
/// generation's, `crate::dlssfg`): its owner sends it to the graphics
/// queue itself, and lands it once it knows the list has run. With the
/// sums on only; nothing otherwise.
#[derive(Default)]
pub(crate) struct OwnerLanded {
    zones: OnList,
    /// How the list was sent, a submission of its own.
    sent: Sending,
}

impl OwnerLanded {
    /// At the start of `list`, open: its first timestamp, under `name`.
    /// The marks of a run before it that did not land ([`Self::landed`])
    /// are dropped.
    pub(crate) fn begin(&mut self, list: &ID3D12GraphicsCommandList, name: &'static str) {
        if !times() {
            return;
        }
        self.zones.reset();
        {
            let mut m = self.zones.marks();
            if m.stamps.is_none() {
                // Its marks, the close's, and a measured read-back's.
                m.stamps = stamps(OWNER_LANDED_MARKS as u32 + 2);
            }
            if m.stamps.is_none() {
                return;
            }
        }
        marked(list, &self.zones, key(name), None, Cow::Borrowed(name));
    }

    /// Before work of another kind is recorded into `list`: a mark under
    /// `name`, if the last one was under another. Nothing if [`Self::begin`]
    /// took no timestamp; a mark past [`OWNER_LANDED_MARKS`] is not taken
    /// but counted ([`FULL`]).
    pub(crate) fn mark(&self, list: &ID3D12GraphicsCommandList, name: &'static str) {
        if !times() {
            return;
        }
        let key = key(name);
        if self.zones.key.load(Ordering::Relaxed) == key {
            return;
        }
        let taken = self.zones.marks().marks.len();
        if taken == 0 {
            return;
        }
        if taken == OWNER_LANDED_MARKS {
            FULL.fetch_add(1, Ordering::Relaxed);
            return;
        }
        marked(list, &self.zones, key, None, Cow::Borrowed(name));
    }

    /// Before `list` is closed and sent to the graphics queue, behind
    /// everything recorded into it: [`close`] for it, and how it is sent.
    pub(crate) fn close(&mut self, host: &crate::host::Host, list: &ID3D12GraphicsCommandList) {
        if !times() {
            return;
        }
        close_on(list, &self.zones);
        if self.zones.marks().closed != 0 {
            self.sent = Sending::now(host, crate::queues::GRAPHICS);
        }
    }

    /// The list was closed and not sent after all: nothing of it lands.
    pub(crate) fn not_sent(&mut self) {
        if times() {
            self.zones.reset();
        }
    }

    /// The card has run the list, which the caller knows by the fence it
    /// signalled behind it: [`landed`] for it, once for each run. Lists of
    /// one owner land in the order they ran.
    pub(crate) fn landed(&mut self) {
        if !times() {
            return;
        }
        landed_on(crate::queues::GRAPHICS, &self.zones, self.sent);
        self.zones.reset();
    }
}

/// A wait a host queue was told to make before it runs what is sent to it
/// from then on ([`behind`]): for the copy queue's fence.
pub(crate) const WAIT_COPY: u8 = 1;
/// For the other host queue's fence.
pub(crate) const WAIT_OTHER: u8 = 2;
/// The compute queue's, for the relay's fetch of card copies.
pub(crate) const WAIT_FETCH: u8 = 4;

/// The waits (`WAIT_`) put on each host queue since a submission's first
/// lists were last sent to it.
static WAITS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];

/// Host queue `queue` was told to make the wait `what` (a `WAIT_`): the
/// next submission sent to it stands behind it. With the sums on only.
pub(crate) fn behind(queue: usize, what: u8) {
    if times() {
        WAITS[queue].fetch_or(what, Ordering::Relaxed);
    }
}

/// What a submission stood behind, for the report: the waits `behind`
/// (`WAIT_` bits) put on its queue ahead of it.
fn behind_name(behind: u8) -> &'static str {
    match behind {
        0 => "no wait put on the queue",
        WAIT_COPY => "behind a wait for the copy queue",
        WAIT_OTHER => "behind a wait for the other queue",
        WAIT_FETCH => "behind a wait for the relay's fetch",
        _ => "behind waits of several kinds",
    }
}

/// How lists came to their queue: the submission they were sent as, by a
/// number of its own (0: none taken); what the queue's clock read before
/// the call that sent its first lists (0: not read); and the waits put on
/// the queue ahead of them (`WAIT_` bits).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sending {
    submission: u64,
    clock: u64,
    behind: u8,
}

impl Sending {
    /// A submission about to go to host queue `queue`.
    fn now(host: &crate::host::Host, queue: usize) -> Self {
        static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock: host.queue_clock(queue).map_or(0, |(now, _)| now),
            behind: WAITS[queue].swap(0, Ordering::Relaxed),
        }
    }
}

thread_local! {
    /// How the submission this thread prepares was sent, from its first
    /// lists' send on.
    static SENT: Cell<Sending> = const { Cell::new(Sending { submission: 0, clock: 0, behind: 0 }) };
}

/// Before lists of the submission this thread prepares go to host queue
/// `queue`: noted at the first of them, for the time between lists
/// ([`between`]). With the sums on only.
pub(crate) fn sending(host: &crate::host::Host, queue: usize) {
    if !times() {
        return;
    }
    if SENT.get().submission == 0 {
        SENT.set(Sending::now(host, queue));
    } else {
        // A wait put between a submission's sends holds lists inside it,
        // not the next submission.
        WAITS[queue].store(0, Ordering::Relaxed);
    }
}

/// What [`sending`] noted for the submission this thread prepared, for its
/// flight, which lands its lists with it ([`landed`]).
pub(crate) fn sent_at() -> Sending {
    SENT.take()
}

/// In a submission's preparing on host queue `queue`, once the lists of
/// the layer's own that run before its title list of place `run` (in the
/// order they run) are recorded: those not placed yet are placed there.
pub(crate) fn layers_before(run: usize, queue: usize) {
    if !on() {
        return;
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow_mut().iter_mut().filter(|x| !x.ahead && x.at.is_none()) {
            (layer.at, layer.queue) = (Some(run), queue);
        }
    });
}

/// At the end of a submission's preparing on host queue `queue`, with
/// `runs` title lists: the lists of the layer's own it recorded, those not
/// placed yet behind every title list, in the order the queues run them
/// (the sends ahead first). For its flight, which lands them
/// ([`layers_landed`]).
pub(crate) fn layers_sent(runs: usize, queue: usize) -> Vec<Layer> {
    if !on() {
        return Vec::new();
    }
    layers_before(runs, queue);
    let mut layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    layers.sort_by_key(|l| (l.at.unwrap_or(0), !l.ahead));
    layers
}

/// At the end of a submission waited for at once, once it has run: the
/// lists of the layer's own it recorded are not read, as its title lists
/// are not.
pub(crate) fn layers_unread() {
    if !on() {
        return;
    }
    SENT.take();
    let layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(layers);
}

/// As a flight lands, before its title list of place `run` in the order
/// they ran (`usize::MAX`: behind the last): its lists of the layer's own
/// that ran before it ([`layers_sent`]), each as [`landed`] lands a list.
/// `sent`: the flight's [`sent_at`].
pub(crate) fn layers_landed(layers: &mut Vec<Layer>, run: usize, sent: Sending) {
    if layers.is_empty() {
        return;
    }
    let n = layers.iter().take_while(|l| l.at.unwrap_or(0) <= run).count();
    let done: Vec<Layer> = layers.drain(..n).collect();
    for layer in &done {
        landed_on(layer.queue, &layer.zones, if layer.ahead { layer.sent } else { sent });
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(done);
}

/// A host queue's row in the profiler, and when the profiler was last told
/// what the queue's clock reads.
struct Row {
    row: larp_tracy::CardRow,
    synced: Mutex<std::time::Instant>,
}

/// Host queue `queue`'s row, made at its first use; the profiler is told
/// the clock's reading again every second.
fn row(queue: usize) -> Option<&'static larp_tracy::CardRow> {
    static ROWS: [OnceLock<Option<Row>>; 2] = [const { OnceLock::new() }; 2];
    let host = crate::host::host()?;
    let row = ROWS[queue]
        .get_or_init(|| {
            let made = host.queue_clock(queue).and_then(|(now, hz)| {
                let name = ["card: graphics queue", "card: compute queue"][queue];
                larp_tracy::CardRow::new(name, now as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if made.is_none() {
                tracing::warn!(queue, "card time zones: none for this queue; its clock could not be read against ours");
            }
            made.map(|row| Row { row, synced: Mutex::new(std::time::Instant::now()) })
        })
        .as_ref()?;
    let mut synced = row.synced.lock().unwrap_or_else(|e| e.into_inner());
    if synced.elapsed().as_secs() >= 1
        && let Some((now, _)) = host.queue_clock(queue)
    {
        row.row.sync(now as i64);
        *synced = std::time::Instant::now();
    }
    Some(&row.row)
}

/// After the card ran `list` on host queue `queue`, lists in the order it
/// ran them: the list's zones, to the profiler. `sent`: how the list's
/// submission was sent ([`sent_at`]).
pub(crate) fn landed(queue: usize, list: &HostList, sent: Sending) {
    if !on() {
        return;
    }
    landed_on(queue, &list.zones, sent);
}

/// [`landed`] for a list whose marks are `zones`.
fn landed_on(queue: usize, zones: &OnList, sent: Sending) {
    let m = zones.marks();
    let Some(stamps) = m.stamps.as_ref().filter(|_| m.closed == m.marks.len() + 1) else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied `closed` timestamps
    // into; the run is over.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, m.closed + usize::from(m.probed)) };
    if times() {
        sum(queue, &m.marks, t);
        // The list's end: its close, or behind the read-back a close that
        // measured it took first, so that the time to the next list holds
        // one read-back as any list's does.
        let mut end = t[m.closed - 1];
        if m.probed {
            READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()).add(t[m.closed].saturating_sub(end));
            end = end.max(t[m.closed]);
        }
        SPANS[queue].lock().unwrap_or_else(|e| e.into_inner()).spans.push(Span {
            start: t[0],
            end,
            sent,
            last: m.marks[m.marks.len() - 1].name.clone(),
        });
    }
    if !larp_tracy::ON || !larp_tracy::connected() {
        return;
    }
    let Some(row) = row(queue) else {
        return;
    };
    let same = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut i = 0;
    while i < m.marks.len() {
        let scope = m.marks[i].scope;
        let end = (i + 1..m.marks.len()).find(|&j| !same(m.marks[j].scope, scope)).unwrap_or(m.marks.len());
        if let Some(scope) = scope {
            row.begin(scope, t[i] as i64);
        }
        for k in i..end {
            row.begin(&m.marks[k].name, t[k] as i64);
            row.end(t[k + 1] as i64);
        }
        if scope.is_some() {
            row.end(t[end] as i64);
        }
        i = end;
    }
}

/// What the card's time by what ran holds of one kind of work on one queue
/// since the last report: its stretches, their ticks, the longest one's.
#[derive(Default, Clone, Copy)]
struct Sum {
    stretches: u64,
    ticks: u64,
    longest: u64,
}

/// [`Sum`]s by mark name, per host queue.
static SUMS: [Mutex<Option<std::collections::HashMap<String, Sum>>>; 2] = [const { Mutex::new(None) }; 2];

/// The lengths [`report`] sorts every stretch of a class by, in
/// microseconds: under each, and from the last up. Many short stretches
/// are work whose cost is by the stretch (what stands between two
/// timestamps whatever is drawn or dispatched); few long ones are work
/// by the pixel or the element.
const LENGTHS_US: [u64; 5] = [5, 10, 20, 50, 200];

/// Per host queue, class ([`class`]) and length ([`LENGTHS_US`]): the
/// stretches since the last report and their ticks.
static LENGTHS: [Mutex<[[(u64, u64); LENGTHS_US.len() + 1]; CLASSES.len()]>; 2] =
    [const { Mutex::new([[(0, 0); LENGTHS_US.len() + 1]; CLASSES.len()]) }; 2];

/// The dispatch counts [`RUNS`] and [`AGAIN`] bucket their rows by: under
/// each, and from the last up.
const RUN_OF: [u64; 3] = [2, 5, 21];

/// The bucket of a count of dispatches: an index of [`RUN_OF`] and one
/// past it.
fn run_of(dispatches: u64) -> usize {
    RUN_OF.iter().position(|&most| dispatches < most).unwrap_or(RUN_OF.len())
}

/// What [`RUNS`] and [`AGAIN`] hold of one bucket: the stretches since the
/// last report, the dispatches in them, their ticks; and of them those
/// with no barrier of the title's recorded inside
/// ([`counted_title_barrier`]), and those with none that asks the direct
/// queue (the rest of the title's barriers a compute run moved to a list
/// of the compute kind could take along).
#[derive(Default, Clone, Copy)]
struct Runs {
    stretches: u64,
    dispatches: u64,
    ticks: u64,
    clean_stretches: u64,
    clean_dispatches: u64,
    clean_ticks: u64,
    movable_stretches: u64,
    movable_dispatches: u64,
    movable_ticks: u64,
    /// Of the stretches with a blocker ([`Mark::asks`]), those whose
    /// blockers hold each kind: a sync bit, a target or depth layout, a
    /// generic-read layout.
    kind_stretches: [u64; 3],
}

impl Runs {
    /// A row as it starts ([`RUNS`] and [`AGAIN`] are made of it).
    const ZERO: Runs = Runs {
        stretches: 0,
        dispatches: 0,
        ticks: 0,
        clean_stretches: 0,
        clean_dispatches: 0,
        clean_ticks: 0,
        movable_stretches: 0,
        movable_dispatches: 0,
        movable_ticks: 0,
        kind_stretches: [0; 3],
    };

    fn add(&mut self, dispatches: u64, ticks: u64, clean: bool, asks: u64) {
        self.stretches += 1;
        self.dispatches += dispatches;
        self.ticks += ticks;
        if clean {
            self.clean_stretches += 1;
            self.clean_dispatches += dispatches;
            self.clean_ticks += ticks;
        }
        if asks == 0 {
            self.movable_stretches += 1;
            self.movable_dispatches += dispatches;
            self.movable_ticks += ticks;
        } else {
            for (k, kind) in self.kind_stretches.iter_mut().enumerate() {
                if asks & (1 << k) != 0 {
                    *kind += 1;
                }
            }
        }
    }
}

/// Per host queue, by the dispatches in them ([`run_of`]): the compute
/// runs of a landed list's marks ([`compute_runs`]) since the last report.
static RUNS: [Mutex<[Runs; RUN_OF.len() + 1]>; 2] =
    [const { Mutex::new([Runs::ZERO; RUN_OF.len() + 1]) }; 2];

/// Per host queue, by the dispatches they hold ([`run_of`]): the marks of
/// the dispatch class since the last report — a program dispatched again
/// with no mark between holds its repeats under one mark.
static AGAIN: [Mutex<[Runs; RUN_OF.len() + 1]>; 2] =
    [const { Mutex::new([Runs::ZERO; RUN_OF.len() + 1]) }; 2];

/// Per host queue, by the dispatches in them ([`run_of`]): the stretches
/// of a landed list's marks between the barriers that ask the direct queue
/// ([`compute_cut`]) since the last report. What the compute runs hold cut
/// at their blockers: the share that could move to a queue of the compute
/// kind a list at a time, whatever its barriers.
static SUBS: [Mutex<[Runs; RUN_OF.len() + 1]>; 2] =
    [const { Mutex::new([Runs::ZERO; RUN_OF.len() + 1]) }; 2];

/// The compute runs among `marks`, their ticks per mark in `t` (one behind
/// each, the close's behind the last): each a run of marks of the dispatch
/// class, one after the other, ended by a mark of another kind or the
/// list's end. What each holds: the dispatches, the barriers of the title's, of
/// them what asks the direct queue ([`Mark::asks`]), recorded under its marks
/// ([`counted_dispatch`], [`counted_title_barrier`]), and its ticks.
fn compute_runs<'a>(marks: &'a [Mark], t: &'a [u64]) -> impl Iterator<Item = (u64, u64, u64, u64)> + 'a {
    let mut marks = marks.iter().enumerate().peekable();
    std::iter::from_fn(move || {
        while marks.peek().is_some_and(|(_, m)| class(m.name.as_ref()) != 3) {
            marks.next();
        }
        marks.peek()?;
        let mut held = (0u64, 0u64, 0u64, 0u64);
        for (k, mark) in marks.by_ref() {
            if class(mark.name.as_ref()) != 3 {
                break;
            }
            held = (
                held.0 + u64::from(mark.dispatches),
                held.1 + u64::from(mark.barriers),
                held.2 | u64::from(mark.asks),
                held.3 + t[k + 1].saturating_sub(t[k]),
            );
        }
        Some(held)
    })
}

/// The stretches of `marks`, their ticks per mark in `t` (one behind each,
/// the close's behind the last), between the barriers that ask the direct
/// queue: the compute runs of [`compute_runs`] cut at every mark that
/// holds one ([`Mark::asks`]) and at every mark of another kind, the
/// list's end as they all. What each holds: the dispatches and the ticks
/// of its marks. A mark that holds a blocker counts none of its own: the
/// barrier stands somewhere among its dispatches, and where is not told.
fn compute_cut<'a>(marks: &'a [Mark], t: &'a [u64]) -> impl Iterator<Item = (u64, u64)> + 'a {
    let mut marks = marks.iter().enumerate().peekable();
    std::iter::from_fn(move || {
        while marks.peek().is_some_and(|(_, m)| class(m.name.as_ref()) != 3 || m.asks != 0) {
            marks.next();
        }
        marks.peek()?;
        let mut held = (0u64, 0u64);
        for (k, mark) in marks.by_ref() {
            if class(mark.name.as_ref()) != 3 || mark.asks != 0 {
                break;
            }
            held = (held.0 + u64::from(mark.dispatches), held.1 + t[k + 1].saturating_sub(t[k]));
        }
        Some(held)
    })
}

/// Adds a landed list's stretches to the sums of `queue`.
fn sum(queue: usize, marks: &[Mark], t: &[u64]) {
    // The queue's ticks a second, asked once.
    static HZ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let mut hz = HZ[queue].load(Ordering::Relaxed);
    if hz == 0 {
        hz = crate::host::host_if_initialized().and_then(|h| h.queue_clock(queue)).map_or(0, |(_, hz)| hz);
        HZ[queue].store(hz, Ordering::Relaxed);
    }
    let mut lengths = LENGTHS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut sums = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut runs = RUNS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut again = AGAIN[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut subs = SUBS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    for (k, mark) in marks.iter().enumerate() {
        let ticks = t[k + 1].saturating_sub(t[k]);
        if hz != 0 {
            let us = ticks.saturating_mul(1_000_000) / hz;
            let length = LENGTHS_US.iter().position(|&most| us < most).unwrap_or(LENGTHS_US.len());
            let l = &mut lengths[class(mark.name.as_ref())][length];
            *l = (l.0 + 1, l.1 + ticks);
        }
        if class(mark.name.as_ref()) == 3 {
            again[run_of(u64::from(mark.dispatches))].add(
                u64::from(mark.dispatches),
                ticks,
                mark.barriers == 0,
                u64::from(mark.asks),
            );
        }
        let s = match sums.get_mut(mark.name.as_ref()) {
            Some(s) => s,
            None => sums.entry(mark.name.as_ref().to_owned()).or_default(),
        };
        s.stretches += 1;
        s.ticks += ticks;
        s.longest = s.longest.max(ticks);
    }
    for (dispatches, barriers, asks, ticks) in compute_runs(marks, t) {
        runs[run_of(dispatches)].add(dispatches, ticks, barriers == 0, asks);
    }
    for (dispatches, ticks) in compute_cut(marks, t) {
        subs[run_of(dispatches)].add(dispatches, ticks, false, 0);
    }
}

/// The name of the time on a queue between its lists ([`between`]).
const BETWEEN: &str = "between lists";

/// A list landed on a host queue: its first and last timestamp, how it was
/// sent, and the name of its last mark.
struct Span {
    start: u64,
    end: u64,
    sent: Sending,
    last: Cow<'static, str>,
}

/// A host queue's lists landed since the last report, and of those before
/// the one that reached furthest: its last timestamp, its last mark and
/// its submission.
struct Spans {
    spans: Vec<Span>,
    reach: u64,
    last: Cow<'static, str>,
    submission: u64,
}

/// [`Spans`] per host queue.
static SPANS: [Mutex<Spans>; 2] =
    [const { Mutex::new(Spans { spans: Vec::new(), reach: 0, last: Cow::Borrowed(""), submission: 0 }) }; 2];

/// The time on a host queue that no landed list's timestamps cover
/// ([`between`]).
#[derive(Default)]
struct Gaps {
    all: Sum,
    /// Between two lists of one submission.
    inside: Sum,
    /// Before a submission's first list, until the submission was sent:
    /// the queue had nothing to run.
    unsent: Sum,
    /// Before a submission's first list, from when it was sent; and by the
    /// waits put on the queue ahead of the submission (`WAIT_` bits).
    sent: Sum,
    sent_behind: [Sum; 8],
    /// Of `sent_behind`, the stretches before a submission sent less than
    /// [`SENT_LATE_MS`] before the list ahead of it ended, or after: what
    /// the queue was told to wait for may still have been running.
    sent_late: [Sum; 8],
    /// By the same waits: how long a submission had been sent when the
    /// list ahead of it ended, of those sent before that.
    sent_lead: [Sum; 8],
    /// Before a submission's first list, when it was sent not read.
    unknown: Sum,
    /// `inside` and `sent`, by the last kind of work before the stretch.
    after: std::collections::HashMap<String, Sum>,
}

impl Sum {
    fn add(&mut self, ticks: u64) {
        if ticks > 0 {
            self.stretches += 1;
            self.ticks += ticks;
            self.longest = self.longest.max(ticks);
        }
    }
}

/// A submission sent less than this before the list ahead of it ended is
/// counted apart ([`Gaps`]): the copies and the other queue's work it was
/// put behind are sent just ahead of it, and take about this long or less.
const SENT_LATE_MS: u64 = 1;

/// The time on host queue `queue` since the last report that no landed
/// list's timestamps cover: each stretch from the end of one list to the
/// start of the next, in the order of their timestamps, by how the next
/// came to the queue ([`Gaps`]). The clock at a send is read on the
/// sending thread before the call that sends, so what the host's own
/// queueing of the call takes counts as time the queue had the list.
/// `late`: [`SENT_LATE_MS`] in the queue's ticks.
fn between(queue: usize, late: u64) -> Gaps {
    let mut spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut landed = std::mem::take(&mut spans.spans);
    landed.sort_unstable_by_key(|s| s.start);
    let mut gaps = Gaps::default();
    for s in landed {
        if spans.reach != 0 && s.start > spans.reach {
            let gap = s.start - spans.reach;
            gaps.all.add(gap);
            let had = if s.sent.submission != 0 && s.sent.submission == spans.submission {
                gaps.inside.add(gap);
                gap
            } else if s.sent.clock == 0 {
                gaps.unknown.add(gap);
                0
            } else {
                let cut = s.sent.clock.clamp(spans.reach, s.start);
                gaps.unsent.add(cut - spans.reach);
                gaps.sent.add(s.start - cut);
                let behind = usize::from(s.sent.behind & 7);
                gaps.sent_behind[behind].add(s.start - cut);
                let lead = spans.reach.saturating_sub(s.sent.clock);
                gaps.sent_lead[behind].add(lead);
                if lead < late {
                    gaps.sent_late[behind].add(s.start - cut);
                }
                s.start - cut
            };
            if had > 0 {
                match gaps.after.get_mut(spans.last.as_ref()) {
                    Some(sum) => sum.add(had),
                    None => gaps.after.entry(spans.last.as_ref().to_owned()).or_default().add(had),
                }
            }
        }
        if s.end >= spans.reach {
            (spans.reach, spans.last, spans.submission) = (s.end, s.last, s.sent.submission);
        }
    }
    gaps
}

/// With `LARP_CARD_TIMES`, behind the frame line: the card's time since
/// the last report by what ran, over the frames presented since. Per queue the sum of all
/// stretches a frame and the marks full lists did not take; then the
/// heaviest forty kinds of both queues with their milliseconds a frame,
/// stretches a frame and longest stretch, the time between lists
/// ([`between`]) among them but not in the queue's sum (all of it, its
/// parts, what the lists' read-backs took by those measured, and on the
/// graphics queue the three heaviest kinds of work that the time a list
/// was the queue's and not begun followed); then the draws
/// summed over all pipelines by the program of their last stage, the
/// heaviest thirty.
pub(crate) fn report() {
    if !times() {
        return;
    }
    let frames = FRAMES.swap(0, Ordering::Relaxed).max(1) as f64;
    let mut all: Vec<(f64, f64, f64, String)> = Vec::new();
    let mut queues = [(0.0, 0); 2];
    // The draws again by the program of their last stage: one pixel
    // program is in many pipelines, each too light for the forty.
    let mut last_stage: std::collections::HashMap<String, f64> = Default::default();
    // Per queue, by the waits put on it: how its submissions stood.
    let mut stood: Vec<String> = Vec::new();
    // Per queue: the compute runs, the dispatch marks by the dispatches
    // they hold, and the compute runs cut at the barriers that ask the
    // direct queue, in the report's words below.
    let mut run_lines: Vec<String> = Vec::new();
    let mut again_lines: Vec<String> = Vec::new();
    let mut cut_lines: Vec<String> = Vec::new();
    // Both queues' stretches by class ([`class`]): milliseconds, stretches, kinds.
    let mut classes = [(0.0f64, 0u64, 0usize); CLASSES.len()];
    let mut gaps_ms = 0.0;
    let mut by_length = [[(0.0f64, 0.0f64); LENGTHS_US.len() + 1]; CLASSES.len()];
    for queue in 0..2 {
        let hz = crate::host::host_if_initialized()
            .and_then(|h| h.queue_clock(queue))
            .map(|(_, hz)| hz)
            .filter(|&hz| hz != 0);
        let gaps = between(queue, hz.map_or(0, |hz| hz * SENT_LATE_MS / 1000));
        let Some(sums) = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            continue;
        };
        let Some(hz) = hz else {
            continue;
        };
        let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
        let lengths = std::mem::take(&mut *LENGTHS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        let runs = std::mem::take(&mut *RUNS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        let again = std::mem::take(&mut *AGAIN[queue].lock().unwrap_or_else(|e| e.into_inner()));
        let subs = std::mem::take(&mut *SUBS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        // One row of the compute runs or of the dispatch marks they are
        // told from, in the report's words: what there is of it a frame,
        // and of it what has no barrier of the title's inside, and what
        // has none that asks the direct queue (the rest a list of the
        // compute kind could take along).
        let row = |r: &Runs| {
            if r.stretches == 0 {
                "none".to_owned()
            } else {
                format!(
                    "{:.1} stretches, {:.1} dispatches, {:.3} ms; of them with no barrier of the title's \
                     inside: {:.1} stretches, {:.1} dispatches, {:.3} ms; with none a list of the compute \
                     kind cannot record: {:.1} stretches, {:.1} dispatches, {:.3} ms; of the rest, whose \
                     blockers hold: a graphics sync bit {:.1}, a target or depth layout {:.1}, a \
                     generic-read layout {:.1}",
                    r.stretches as f64 / frames,
                    r.dispatches as f64 / frames,
                    ms(r.ticks) / frames,
                    r.clean_stretches as f64 / frames,
                    r.clean_dispatches as f64 / frames,
                    ms(r.clean_ticks) / frames,
                    r.movable_stretches as f64 / frames,
                    r.movable_dispatches as f64 / frames,
                    ms(r.movable_ticks) / frames,
                    r.kind_stretches[0] as f64 / frames,
                    r.kind_stretches[1] as f64 / frames,
                    r.kind_stretches[2] as f64 / frames,
                )
            }
        };
        if runs.iter().any(|r| r.stretches != 0) {
            let by: Vec<String> = runs
                .iter()
                .zip(["of one program", "2-4 dispatches", "5-20 dispatches", "more dispatches"])
                .map(|(r, name)| format!("{name}: {}", row(r)))
                .collect();
            run_lines.push(format!("{}queue: {}", ["graphics ", "compute "][queue], by.join("; ")));
        }
        if again.iter().any(|r| r.stretches != 0) {
            let by: Vec<String> = again
                .iter()
                .zip(["of one dispatch", "2-4 dispatches", "5-20 dispatches", "more dispatches"])
                .map(|(r, name)| format!("{name}: {}", row(r)))
                .collect();
            again_lines.push(format!("{}queue: {}", ["graphics ", "compute "][queue], by.join("; ")));
        }
        if subs.iter().any(|r| r.stretches != 0) {
            // The cut needs only the stretch, its dispatches and its time.
            let by: Vec<String> = subs
                .iter()
                .zip(["of one program", "2-4 dispatches", "5-20 dispatches", "more dispatches"])
                .map(|(r, name)| {
                    format!(
                        "{name}: {:.1} stretches, {:.1} dispatches, {:.3} ms",
                        r.stretches as f64 / frames,
                        r.dispatches as f64 / frames,
                        ms(r.ticks) / frames,
                    )
                })
                .collect();
            cut_lines.push(format!("{}queue: {}", ["graphics ", "compute "][queue], by.join("; ")));
        }
        for (class, of_class) in lengths.iter().enumerate() {
            for (length, &(stretches, ticks)) in of_class.iter().enumerate() {
                let l = &mut by_length[class][length];
                *l = (l.0 + stretches as f64 / frames, l.1 + ms(ticks) / frames);
            }
        }
        queues[queue] = (sums.values().map(|s| ms(s.ticks)).sum::<f64>() / frames, sums.len());
        let tag = ["", " (compute queue)"][queue];
        for (name, s) in &sums {
            if let Some(programs) = name.strip_prefix(DRAWS) {
                let last = programs.rsplit(" + ").next().unwrap_or(programs);
                *last_stage.entry(last.to_owned()).or_default() += ms(s.ticks) / frames;
            }
        }
        for (name, s) in &sums {
            let c = &mut classes[class(name)];
            *c = (c.0 + ms(s.ticks) / frames, c.1 + s.stretches, c.2 + 1);
        }
        gaps_ms += ms(gaps.all.ticks) / frames;
        all.extend(
            sums.into_iter()
                .map(|(name, s)| (ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), format!("{name}{tag}"))),
        );
        let mut gap = |s: Sum, name: String| {
            if s.stretches > 0 {
                all.push((ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), name));
            }
        };
        gap(gaps.all, format!("{BETWEEN}{tag}"));
        gap(gaps.inside, format!("{BETWEEN}: lists of one submission{tag}"));
        gap(gaps.unsent, format!("{BETWEEN}: a submission not yet sent{tag}"));
        gap(gaps.sent, format!("{BETWEEN}: a submission sent and not begun{tag}"));
        for (behind, s) in gaps.sent_behind.into_iter().enumerate() {
            if s.stretches > 0 {
                let (late, lead) = (gaps.sent_late[behind], gaps.sent_lead[behind]);
                stood.push(format!(
                    "{}{tag} {:.3} ms in {:.1} stretches, of them {:.3} ms in {:.1} before a submission sent under \
                     {SENT_LATE_MS} ms before the list ahead of it ended or after; {:.1} were sent before that, by {:.2} \
                     ms on average and {:.2} at most",
                    behind_name(behind as u8),
                    ms(s.ticks) / frames,
                    s.stretches as f64 / frames,
                    ms(late.ticks) / frames,
                    late.stretches as f64 / frames,
                    lead.stretches as f64 / frames,
                    ms(lead.ticks) / lead.stretches.max(1) as f64,
                    ms(lead.longest),
                ));
            }
            gap(s, format!("{BETWEEN}: a submission sent and not begun, {}{tag}", behind_name(behind as u8)));
        }
        gap(gaps.unknown, format!("{BETWEEN}: when a submission was sent not read{tag}"));
        // What the read-backs of all the lists took, by those measured.
        let mut read = std::mem::take(&mut *READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        (read.ticks, read.stretches) = (read.ticks * PROBE_EVERY, read.stretches * PROBE_EVERY);
        gap(read, format!("{BETWEEN}: the lists' read-backs of their timestamps, by one in {PROBE_EVERY} measured{tag}"));
        if queue == crate::queues::GRAPHICS {
            let mut after: Vec<(String, Sum)> = gaps.after.into_iter().collect();
            after.sort_by_key(|(_, s)| std::cmp::Reverse(s.ticks));
            for (name, s) in after.into_iter().take(3) {
                gap(s, format!("{BETWEEN}: a list the queue had and not begun, after {name}"));
            }
        }
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let heaviest: Vec<String> =
        all.iter().take(40).map(|(ms, n, longest, name)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})")).collect();
    let mut last_stage: Vec<(String, f64)> = last_stage.into_iter().collect();
    last_stage.sort_by(|a, b| b.1.total_cmp(&a.1));
    let draws: Vec<String> = last_stage.iter().take(30).map(|(name, ms)| format!("{name} {ms:.3}")).collect();
    tracing::info!(
        "the card's time by what ran (LARP_CARD_TIMES), per frame over {frames:.0} frames: graphics queue {:.2} ms in {} kinds, compute \
         queue {:.2} ms in {} kinds, {:.1} marks not taken (list full); the heaviest as ms a frame (stretches a \
         frame, the longest stretch in ms): {}; the draws of all pipelines by their last stage's program (the pixel \
         program where there is one), the heaviest thirty of {} as ms a frame: {}",
        queues[0].0,
        queues[0].1,
        queues[1].0,
        queues[1].1,
        FULL.swap(0, Ordering::Relaxed) as f64 / frames,
        heaviest.join("; "),
        last_stage.len(),
        draws.join("; ")
    );
    let by_class: Vec<String> = CLASSES
        .iter()
        .zip(classes)
        .map(|(name, (ms, stretches, kinds))| format!("{name} {ms:.3} ({:.1}, {kinds})", stretches as f64 / frames))
        .collect();
    tracing::info!(
        "the card's time by class (LARP_CARD_TIMES), per frame over {frames:.0} frames, both queues, as ms a frame (stretches a          frame, kinds): {}; all stretches {:.1} a frame; between lists {gaps_ms:.3} ms, not in the classes",
        by_class.join("; "),
        classes.iter().map(|c| c.1).sum::<u64>() as f64 / frames,
    );
    let lengths: Vec<String> = CLASSES
        .iter()
        .zip(by_length)
        .filter(|(_, of_class)| of_class.iter().any(|l| l.0 > 0.0))
        .map(|(name, of_class)| {
            let each: Vec<String> = of_class
                .iter()
                .enumerate()
                .map(|(length, (stretches, ms))| match LENGTHS_US.get(length) {
                    Some(most) => format!("under {most} us {stretches:.1} in {ms:.3} ms"),
                    None => format!("longer {stretches:.1} in {ms:.3} ms"),
                })
                .collect();
            format!("{name}: {}", each.join(", "))
        })
        .collect();
    tracing::info!(
        "the card's stretches by class and length (LARP_CARD_TIMES), per frame over {frames:.0} frames, both queues: {}",
        lengths.join("; ")
    );
    if !run_lines.is_empty() {
        tracing::info!(
            "the card's compute runs (LARP_CARD_TIMES), per frame over {frames:.0} frames: runs of consecutive \
             compute programs — a draw, work of the layer's own or the title's at a list's start ends one, and \
             so does a list's end; the title's barrier calls inside one are counted, not the layer's own — by \
             the dispatches in the run (what has no barrier of the title's inside it, and what has none a list \
             of the compute kind cannot record — the title's barriers with no graphics stage or layout in them \
             it could take along — are the share its dispatches could take to a queue of the compute kind): {}",
            run_lines.join("; ")
        );
    }
    if !cut_lines.is_empty() {
        tracing::info!(
            "the card's compute runs cut at the barriers that ask the direct queue (LARP_CARD_TIMES), per frame \
             over {frames:.0} frames: the stretches of dispatch work between the title's barriers a list of the \
             compute kind cannot record, the compute runs above cut at every one of them — what could move to a \
             queue of the compute kind a list at a time, whatever its barriers: {}",
            cut_lines.join("; ")
        );
    }
    if !again_lines.is_empty() {
        tracing::info!(
            "the card's dispatch marks by the dispatches they hold (LARP_CARD_TIMES), per frame over \
             {frames:.0} frames: a program dispatched again with no mark between holds its repeats under one \
             mark; the dispatches after the first of each are what batching the repeats could ask less of \
             (what has no barrier of the title's inside it, and none a list of the compute kind cannot \
             record, is the share that asks nothing of the order): {}",
            again_lines.join("; ")
        );
    }
    crate::framewaits::report(frames);
    crate::tablefill::report(frames);
    crate::descriptor::stage::ways::report(frames);
    if !stood.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (LARP_CARD_TIMES), per frame over {frames:.0} frames, by the \
             waits put on their queue ahead of them: {}",
            stood.join("; ")
        );
    }
}

/// What the name of a graphics pipeline's work starts with ([`pipeline`];
/// [`report`] finds the draws by it).
const DRAWS: &str = "draws: ";

/// The classes [`report`] sums every stretch under ([`class`]), so that the
/// kinds too light for the heaviest forty are counted too.
const CLASSES: [&str; 6] = [
    "draws of mesh pipelines",
    "draws of vertex pipelines",
    "other draws",
    "dispatches",
    "the layer's own passes",
    "the title's work at a list's start and behind its upscaler",
];

/// The class of a mark's name, an index of [`CLASSES`]: a pipeline's draws
/// by its first stages (one with a mesh program is a mesh pipeline), a
/// dispatch (a compute program's name, or "dispatches" without one), the
/// layer's own passes ("layer: "), and the marks that hold no draw or
/// dispatch of the title's ([`START`], [`AFTER_UPSCALER`]). A program the
/// names file names keeps its stage in brackets ([`program`]).
fn class(name: &str) -> usize {
    if let Some(programs) = name.strip_prefix(DRAWS) {
        return if programs.contains("mesh ") {
            0
        } else if programs.contains("vertex ") {
            1
        } else {
            2
        };
    }
    match name {
        "draws" => 2,
        "dispatches" => 3,
        START | AFTER_UPSCALER => 5,
        _ if name.starts_with("layer: ") => 4,
        _ if name.contains("compute ") => 3,
        _ => 5,
    }
}

/// What a pipeline's work goes under: its programs, each by [`program`]
/// and joined by " + ". Made once per pipeline and kept.
pub(crate) fn pipeline(p: &crate::pipeline::host::HostPipeline) -> Cow<'static, str> {
    Cow::Borrowed(p.card_name.get_or_init(|| {
        let programs: Vec<Cow<'static, str>> = p.stages.iter().map(|s| program(s.shader.stage, &s.shader.hash)).collect();
        let text = match (p.compute, programs.is_empty()) {
            (true, true) => "dispatches".to_owned(),
            (true, false) => programs.join(" + "),
            (false, true) => "draws".to_owned(),
            (false, false) => format!("{DRAWS}{}", programs.join(" + ")),
        };
        Box::leak(text.into_boxed_str())
    }))
}

/// A program's name in a mark: the name the names file gives its hash
/// (`LARP_SHADER_NAMES`: a file of lines `hash<TAB>name`, read once),
/// else its stage and hash. With the sums on, the stage and hash follow a
/// name: the sums are read to find a program by.
pub(crate) fn program(stage: &str, hash: &str) -> Cow<'static, str> {
    static NAMES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let text = std::env::var_os("LARP_SHADER_NAMES").and_then(|path| std::fs::read_to_string(path).ok());
        text.iter()
            .flat_map(|t| t.lines())
            .filter_map(|line| {
                let mut columns = line.split('\t');
                let (hash, name) = (columns.next()?, columns.next()?);
                (!name.is_empty()).then(|| (hash.to_owned(), name.to_owned()))
            })
            .collect()
    });
    match names.get(hash) {
        Some(name) if times() => Cow::Owned(format!("{name} [{stage} {hash}]")),
        Some(name) => Cow::Owned(name.clone()),
        None => Cow::Owned(format!("{stage} {hash}")),
    }
}

#[cfg(test)]
mod run_tests {
    use super::{Mark, RUN_OF, START, compute_cut, compute_runs, run_of};
    use std::borrow::Cow;

    /// A mark named `name` with `dispatches` dispatches and `barriers`
    /// barriers of the title's counted under it, `asks` what the blockers
    /// among them ask of the direct queue ([`Mark::asks`]'s bits).
    fn mark(name: &str, dispatches: u32, barriers: u32, asks: u8) -> Mark {
        Mark {
            scope: None,
            name: Cow::Owned(name.to_owned()),
            dispatches,
            barriers,
            asks,
        }
    }

    #[test]
    fn a_count_of_dispatches_finds_its_bucket() {
        let cases = [
            (0u64, 0usize),
            (1, 0),
            (2, 1),
            (4, 1),
            (5, 2),
            (20, 2),
            (21, 3),
            (100, 3),
        ];
        for (n, bucket) in cases {
            assert_eq!(run_of(n), bucket);
            assert!(bucket <= RUN_OF.len());
        }
    }

    /// A run is marks of the dispatch class one after the other; a mark of
    /// another kind ends it, and the list's end does too. What it holds is
    /// the dispatches, the title's barriers under its marks, what the
    /// blockers among them ask of the direct queue, and the ticks of their
    /// stretches.
    #[test]
    fn compute_runs_hold_the_marks_of_the_dispatch_class_between_the_rest() {
        let marks = [
            mark(START, 0, 0, 0),
            mark("compute aaaa", 3, 1, 1),
            mark("draws: vertex bbbb + pixel cccc", 0, 0, 0),
            mark("compute aaaa", 2, 1, 0),
            mark("compute dddd", 4, 2, 6),
            mark("layer: XeSS upscaling", 0, 0, 0),
            mark("compute aaaa", 1, 0, 0),
        ];
        // One timestamp behind each mark and the close's behind the last.
        let t = [10, 20, 30, 40, 55, 60, 70, 75];
        let held: Vec<(u64, u64, u64, u64)> = compute_runs(&marks, &t).collect();
        assert_eq!(
            held,
            [
                (3, 1, 1, 10),  // compute aaaa, ended by the draw's mark
                (6, 3, 6, 20),  // compute aaaa and compute dddd, ended by the layer's own
                (1, 0, 0, 5),   // compute aaaa, ended by the list's end
            ]
        );
    }

    /// Dispatches counted under a mark of another class — a mark the title's
    /// barriers land on after a draw — stay out of every run.
    #[test]
    fn a_lone_dispatch_mark_is_a_run_of_its_own() {
        let marks = [mark("dispatches", 7, 3, 3)];
        let t = [0, 100];
        assert_eq!(compute_runs(&marks, &t).collect::<Vec<_>>(), [(7, 3, 3, 100)]);
    }

    /// A mark that holds a blocker ends a cut stretch: its own dispatches
    /// count nowhere (where among them the barrier stands is not told), a
    /// mark of another kind and the list's end end a stretch as they end a
    /// run.
    #[test]
    fn the_cut_of_a_run_falls_at_every_mark_that_holds_a_blocker() {
        let marks = [
            mark("compute aaaa", 3, 0, 0),
            mark("compute dddd", 2, 1, 4),
            mark("compute eeee", 1, 0, 0),
            mark("draws: vertex bbbb + pixel cccc", 0, 0, 0),
            mark("compute aaaa", 1, 0, 0),
        ];
        let t = [0, 10, 20, 30, 40, 50];
        assert_eq!(compute_cut(&marks, &t).collect::<Vec<_>>(), [(3, 10), (1, 10), (1, 10)]);
    }
}

#[cfg(test)]
mod class_tests {
    use super::{AFTER_UPSCALER, CLASSES, START, class};

    #[test]
    fn a_marks_name_gives_its_class() {
        let cases = [
            ("draws: mesh b7a81f5b96f4ca93 + pixel 43e24028d4a1faef", "draws of mesh pipelines"),
            ("draws: amplification 0123456789abcdef + mesh b7a81f5b96f4ca93", "draws of mesh pipelines"),
            ("draws: vertex 25ebc92075b62822 + pixel 48e74d16cbfa45e3", "draws of vertex pipelines"),
            ("draws: sky [vertex 25ebc92075b62822] + sky [pixel 48e74d16cbfa45e3]", "draws of vertex pipelines"),
            ("draws", "other draws"),
            ("compute 0a5ecfee6b79e13b", "dispatches"),
            ("histogram [compute 0a5ecfee6b79e13b]", "dispatches"),
            ("dispatches", "dispatches"),
            ("layer: ray-tracing structure builds", "the layer's own passes"),
            ("layer: XeSS upscaling", "the layer's own passes"),
            (START, "the title's work at a list's start and behind its upscaler"),
            (AFTER_UPSCALER, "the title's work at a list's start and behind its upscaler"),
        ];
        for (name, wanted) in cases {
            assert_eq!(CLASSES[class(name)], wanted, "{name}");
        }
    }
}

#[cfg(test)]
mod name_tests {
    use super::{AFTER_UPSCALER, START};
    use crate::ffx::Library;

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn the_upscalers_and_the_work_around_them_have_card_names_of_their_own() {
        let names = [
            START,
            crate::dlss::CARD_UPSCALING,
            crate::fsr::card_name(Library::Amd),
            crate::fsr::card_name(Library::Ditto),
            crate::dlssfg::CARD_INPUTS,
            AFTER_UPSCALER,
            crate::hudless::CARD_COPY,
        ];
        let wanted = [
            "list start, before a draw or dispatch",
            "layer: DLSS upscaling",
            "layer: FSR upscaling",
            "layer: DittoSR upscaling",
            "layer: frame generation's copies of depth and motion vectors",
            "the title's work behind its upscaler dispatch",
            "layer: frame generation's copy of the colour without the interface",
        ];
        assert_eq!(names, wanted);
    }
}

#[cfg(test)]
mod owner_landed_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON, ID3D12CommandAllocator, ID3D12Fence,
    };

    const NOTHING: &str = "test: nothing recorded";
    const FIRST: &str = "test: the first copies";
    const SECOND: &str = "test: the second copies";
    const REFUSED: &str = "test: a mark past the list's two";
    const UNSENT: &str = "test: a list not sent";
    const UNLANDED: &str = "test: a run not landed";

    /// The bytes of each buffer the copies read and write.
    const BYTES: u64 = 256 << 20;

    /// A buffer of [`BYTES`] on the card.
    fn buffer(host: &crate::host::Host) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        let state = D3D12_RESOURCE_STATE_COMMON;
        // SAFETY: plain object creation.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut made,
            )
        }
        .expect("a buffer on the card");
        made.expect("a buffer on the card")
    }

    /// The sum under `name` on the graphics queue, if a list landed one.
    fn summed(name: &str) -> Option<Sum> {
        let sums = SUMS[crate::queues::GRAPHICS].lock().unwrap();
        sums.as_ref().and_then(|sums| sums.get(name).copied())
    }

    /// With a D3D12 device and the sums on (the switch is read once, so it
    /// is set for the whole process):
    /// `LARP_CARD_TIMES=1 <larp-gpu test binary> --ignored owner_landed`.
    /// Without the switch nothing is taken and there is nothing to check.
    #[test]
    #[ignore = "requires a D3D12 device and LARP_CARD_TIMES=1"]
    fn a_list_its_owner_lands_is_summed_stretch_by_stretch_under_its_names() {
        if !times() {
            eprintln!("skipped: LARP_CARD_TIMES is not set, so no list takes timestamps");
            return;
        }
        let host = crate::host::host().expect("a D3D12 device");
        // SAFETY: plain object creation.
        let (allocator, list, fence) = unsafe {
            let allocator: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            (allocator, list, fence)
        };
        let (from, to) = (buffer(host), buffer(host));
        let copies = || {
            for _ in 0..4 {
                // SAFETY: an open list and two live buffers of this size.
                unsafe { list.CopyBufferRegion(&to, 0, &from, 0, BYTES) };
            }
        };
        let open = || {
            // SAFETY: the list's last run is over, or it never ran.
            unsafe {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
            }
        };
        let run = |value: u64| {
            // SAFETY: an open list, closed before it runs; our fence.
            unsafe { list.Close().unwrap() };
            host.run_own(&list, &fence, value).unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            // SAFETY: our fence.
            while unsafe { fence.GetCompletedValue() } < value {
                assert!(std::time::Instant::now() < until, "the list did not run");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        let mut marks = OwnerLanded::default();

        // Work behind the second mark only; a third mark is not taken but
        // counted (other tests' lists may count theirs meanwhile).
        open();
        marks.begin(&list, NOTHING);
        marks.mark(&list, FIRST);
        copies();
        let full = FULL.load(Ordering::Relaxed);
        marks.mark(&list, REFUSED);
        assert!(FULL.load(Ordering::Relaxed) > full);
        marks.close(host, &list);
        run(1);
        marks.landed();

        // A run that is not landed: the list's next run drops its marks.
        open();
        marks.begin(&list, UNLANDED);
        marks.close(host, &list);
        run(2);

        // Work behind the first mark; the same name again is no mark; a
        // second landing of one run adds nothing.
        open();
        marks.begin(&list, SECOND);
        copies();
        marks.mark(&list, SECOND);
        marks.close(host, &list);
        run(3);
        marks.landed();
        marks.landed();

        // A list closed and not sent lands nothing.
        open();
        marks.begin(&list, UNSENT);
        marks.close(host, &list);
        // SAFETY: an open list.
        unsafe { list.Close().unwrap() };
        marks.not_sent();
        marks.landed();

        let (first, second) = (summed(FIRST).expect(FIRST), summed(SECOND).expect(SECOND));
        let nothing = summed(NOTHING).expect(NOTHING);
        eprintln!(
            "ticks: {NOTHING} {}, {FIRST} {}, {SECOND} {}",
            nothing.ticks, first.ticks, second.ticks
        );
        assert_eq!(
            (first.stretches, second.stretches, nothing.stretches),
            (1, 1, 1)
        );
        assert!(first.ticks > 0 && second.ticks > 0);
        // The control: a stretch holds the work behind its own mark only.
        assert!(nothing.ticks < first.ticks / 100);
        for name in [REFUSED, UNSENT, UNLANDED] {
            assert!(summed(name).is_none(), "{name}");
        }
    }
}
