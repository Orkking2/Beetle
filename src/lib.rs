use std::{
    alloc::{Layout as AllocLayout, alloc, dealloc, handle_alloc_error},
    cell::UnsafeCell,
    marker::PhantomData,
    mem::{MaybeUninit, align_of, size_of},
    ptr::NonNull,
    slice,
    sync::atomic::{AtomicU8, AtomicUsize, Ordering, fence},
};

use crossbeam_utils::{Backoff, CachePadded};

pub const WRITE: u8 = 0;
pub const READ: u8 = 1;
pub const WRITTEN: u8 = READ;

#[repr(C)]
struct Slot<T> {
    sequence: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
}

impl<T> Slot<T> {
    pub fn new() -> Self {
        Self {
            sequence: AtomicU8::new(0),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    unsafe fn write(&self, val: T) {
        unsafe { self.value.get().as_mut_unchecked().write(val) };
    }

    unsafe fn read(&self) -> T {
        unsafe { self.value.get().as_mut_unchecked().assume_init_read() }
    }
}

pub trait BackoffPolicy {
    fn new() -> Self;
    fn spin(&self);
    fn snooze(&self);
}

impl BackoffPolicy for Backoff {
    fn new() -> Self {
        Backoff::new()
    }

    fn spin(&self) {
        Backoff::spin(self);
    }

    fn snooze(&self) {
        Backoff::snooze(self);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct YieldBackoff;

impl BackoffPolicy for YieldBackoff {
    fn new() -> Self {
        Self
    }

    fn spin(&self) {}

    fn snooze(&self) {
        std::thread::yield_now();
    }
}

pub struct Beetle<'a, T, B: BackoffPolicy = Backoff> {
    beetle: BeetleBytes<'a>,
    capacity: usize,
    slots_offset: usize,
    subblock_mask: usize,
    block_mask: usize,
    pos_mask: usize,
    wrap_mask: usize,
    version_mask: usize,
    version_shift: u32,
    _phantom: PhantomData<(T, B)>,
}

#[allow(dead_code)]
#[repr(C)]
struct BeetleInner<T> {
    phead: CachePadded<AtomicUsize>,
    chead: CachePadded<AtomicUsize>,
    // Runtime block counts cannot appear in Rust array types, so this is the
    // dynamically sized form of `[[Slot<T>; block_size]; num_blocks]`.
    array: [Slot<T>],
}

#[repr(C)]
struct BeetleInnerHeader {
    phead: CachePadded<AtomicUsize>,
    chead: CachePadded<AtomicUsize>,
}

enum BeetleBytes<'a> {
    Owned(AlignedBytes),
    Borrowed {
        ptr: NonNull<u8>,
        len: usize,
        _lifetime: PhantomData<&'a mut [u8]>,
    },
}

impl<'a> BeetleBytes<'a> {
    fn as_ptr(&self) -> *mut u8 {
        match self {
            Self::Owned(bytes) => bytes.as_ptr(),
            Self::Borrowed { ptr, .. } => ptr.as_ptr(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.len(),
            Self::Borrowed { len, .. } => *len,
        }
    }
}

struct AlignedBytes {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

impl AlignedBytes {
    fn new(len: usize, align: usize) -> Self {
        let layout = AllocLayout::from_size_align(len, align)
            .expect("beetle allocation layout must be valid");
        let ptr = unsafe { alloc(layout) };
        let ptr = match NonNull::new(ptr) {
            Some(ptr) => ptr,
            None => handle_alloc_error(layout),
        };

        Self { ptr, len, align }
    }

    fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        let layout = AllocLayout::from_size_align(self.len, self.align)
            .expect("beetle allocation layout must be valid");
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

const META: u32 = 2;
// Slot sequence uses bit 0 as the write/read turn and bits 1..=7 as the
// reservation version copied from the high bits of phead/chead.
const SEQUENCE_VERSION_BITS: u32 = u8::BITS - 1;

#[derive(Clone, Copy)]
struct Layout {
    capacity: usize,
    subblock_mask: usize,
    block_mask: usize,
    pos_mask: usize,
    wrap_mask: usize,
    version_mask: usize,
    version_shift: u32,
}

impl Layout {
    fn new(block_size: usize, num_blocks: usize) -> Self {
        assert!(
            block_size.is_power_of_two(),
            "block_size must be a power of two"
        );
        assert!(
            num_blocks.is_power_of_two(),
            "num_blocks must be a power of two"
        );

        let capacity = block_size
            .checked_mul(num_blocks)
            .expect("beetle capacity must fit in usize");
        let block_bits = block_size.trailing_zeros();
        let num_block_bits = num_blocks.trailing_zeros();
        let block_shift = block_bits + META;
        let wrap_shift = block_shift + num_block_bits;
        let version_shift = wrap_shift + 1;
        assert!(
            version_shift + SEQUENCE_VERSION_BITS <= usize::BITS,
            "usize must be able to fit block masks, the wrap bit, and a u8 sequence version"
        );

        let subblock_mask = (block_size - 1) << META;
        let block_mask = (num_blocks - 1) << block_shift;
        let pos_mask = subblock_mask | block_mask;
        let wrap_mask = 1usize << wrap_shift;
        let version_mask = ((1usize << SEQUENCE_VERSION_BITS) - 1) << version_shift;

        Self {
            capacity,
            subblock_mask,
            block_mask,
            pos_mask,
            wrap_mask,
            version_mask,
            version_shift,
        }
    }
}

unsafe impl<T: Send, B: BackoffPolicy + Send> Send for Beetle<'_, T, B> {}
unsafe impl<T: Send, B: BackoffPolicy + Send> Sync for Beetle<'_, T, B> {}

impl<T, B: BackoffPolicy> Beetle<'_, T, B> {
    const HEAD_POLARITY: usize = 1;
    const HAS_NEXT: usize = Self::HEAD_POLARITY << 1;

    const INCR: usize = 1 << META;

    const SUBBLOCK_SHIFT: u32 = META;

    pub fn new(block_size: usize, num_blocks: usize) -> Self {
        let layout = Layout::new(block_size, num_blocks);
        let required_bytes = Self::required_bytes_for_capacity(layout.capacity);
        let required_alignment = Self::required_alignment();
        let beetle = AlignedBytes::new(required_bytes, required_alignment);

        unsafe {
            Self::initialize_at(beetle.as_ptr(), beetle.len(), layout.capacity);
        }

        Self {
            beetle: BeetleBytes::Owned(beetle),
            capacity: layout.capacity,
            slots_offset: Self::slots_offset(),
            subblock_mask: layout.subblock_mask,
            block_mask: layout.block_mask,
            pos_mask: layout.pos_mask,
            wrap_mask: layout.wrap_mask,
            version_mask: layout.version_mask,
            version_shift: layout.version_shift,
            _phantom: PhantomData,
        }
    }

    pub fn required_bytes(block_size: usize, num_blocks: usize) -> usize {
        let layout = Layout::new(block_size, num_blocks);
        Self::required_bytes_for_capacity(layout.capacity)
    }

    pub const fn required_alignment() -> usize {
        let header = align_of::<BeetleInnerHeader>();
        let slot = align_of::<Slot<T>>();

        if header > slot { header } else { slot }
    }

    fn required_bytes_for_capacity(capacity: usize) -> usize {
        let slots_bytes = size_of::<Slot<T>>()
            .checked_mul(capacity)
            .expect("beetle slot bytes must fit in usize");

        Self::slots_offset()
            .checked_add(slots_bytes)
            .expect("beetle byte size must fit in usize")
    }

    fn slots_offset() -> usize {
        round_up_to(size_of::<BeetleInnerHeader>(), align_of::<Slot<T>>())
    }

    /// Initializes a beetle in caller-provided memory.
    ///
    /// SAFETY: every process/thread using this memory must agree on `T`,
    /// `block_size`, `num_blocks`, and the Beetle crate version/layout.
    pub unsafe fn new_at<'a>(
        block_size: usize,
        num_blocks: usize,
        slice: &'a mut [u8],
    ) -> Beetle<'a, T, B> {
        let layout = Layout::new(block_size, num_blocks);
        let required_bytes = Self::required_bytes_for_capacity(layout.capacity);
        let required_alignment = Self::required_alignment();

        assert!(
            slice.len() >= required_bytes,
            "slice must contain at least {required_bytes} bytes"
        );
        assert!(
            slice.as_mut_ptr() as usize % required_alignment == 0,
            "slice must be aligned to {required_alignment} bytes"
        );

        unsafe {
            Self::initialize_at(slice.as_mut_ptr(), slice.len(), layout.capacity);
        }

        Beetle {
            beetle: BeetleBytes::Borrowed {
                ptr: NonNull::new(slice.as_mut_ptr()).expect("slice pointers are never null"),
                len: slice.len(),
                _lifetime: PhantomData,
            },
            capacity: layout.capacity,
            slots_offset: Self::slots_offset(),
            subblock_mask: layout.subblock_mask,
            block_mask: layout.block_mask,
            pos_mask: layout.pos_mask,
            wrap_mask: layout.wrap_mask,
            version_mask: layout.version_mask,
            version_shift: layout.version_shift,
            _phantom: PhantomData,
        }
    }

    unsafe fn initialize_at(ptr: *mut u8, len: usize, capacity: usize) {
        debug_assert!(len >= Self::required_bytes_for_capacity(capacity));
        debug_assert!(ptr as usize % Self::required_alignment() == 0);

        let header = ptr.cast::<BeetleInnerHeader>();
        unsafe {
            header.write(BeetleInnerHeader {
                phead: CachePadded::new(AtomicUsize::new(0)),
                chead: CachePadded::new(AtomicUsize::new(0)),
            });

            let slots = ptr.add(Self::slots_offset()).cast::<Slot<T>>();

            for index in 0..capacity {
                slots.add(index).write(Slot::new());
            }
        }
    }

    pub fn phead(&self) -> &AtomicUsize {
        &self.header().phead
    }

    pub fn chead(&self) -> &AtomicUsize {
        &self.header().chead
    }

    fn header(&self) -> &BeetleInnerHeader {
        unsafe { &*self.beetle.as_ptr().cast::<BeetleInnerHeader>() }
    }

    fn slots(&self) -> &[Slot<T>] {
        debug_assert!(self.beetle.len() >= Self::required_bytes_for_capacity(self.capacity));
        unsafe {
            slice::from_raw_parts(
                self.beetle
                    .as_ptr()
                    .add(self.slots_offset)
                    .cast::<Slot<T>>(),
                self.capacity,
            )
        }
    }

    fn next_version(&self, head: usize) -> usize {
        head.wrapping_add(1usize << self.version_shift) & self.version_mask
    }

    fn turn(&self, head: usize, turn: u8) -> u8 {
        let version = ((head & self.version_mask) >> self.version_shift) as u8;
        (version << 1) | turn
    }

    fn wait_for_turn(&self, slot: &Slot<T>, turn: u8, backoff: &B) {
        while slot.sequence.load(Ordering::Acquire) != turn {
            backoff.snooze();
        }
    }

    /// Busy wait, running [push](Self::push).
    pub fn busy_wait_push(&self, val: T) {
        let backoff = B::new();
        let mut flag = false;
        let mut opt_val = Some(val);

        while let Some(val) = opt_val {
            if flag {
                backoff.snooze();
            } else {
                flag = true;
            }

            opt_val = self.push(val).err();
        }
    }

    /// Returns Err(val) when trying to push into a full queue.
    pub fn push(&self, val: T) -> Result<(), T> {
        let backoff = B::new();
        let block_mask = self.block_mask;
        let pos_mask = self.pos_mask;
        let wrap_mask = self.wrap_mask;
        let mut phead = self.phead().load(Ordering::Acquire);
        let mut new_phead;

        loop {
            new_phead = phead + Self::INCR;

            if phead & pos_mask == pos_mask {
                let next_version = self.next_version(phead);
                new_phead &= !(wrap_mask | Self::HAS_NEXT | self.version_mask);
                new_phead ^= Self::HEAD_POLARITY;
                new_phead |= next_version;
            }

            if phead & Self::HAS_NEXT == 0 {
                fence(Ordering::SeqCst);
                let chead = self.chead().load(Ordering::Relaxed);

                if phead & Self::HEAD_POLARITY == chead & Self::HEAD_POLARITY {
                    // phead and chead are on the same round, i.e., phead should remain ahead of chead.
                    if !(phead & block_mask == block_mask && chead & block_mask == 0) {
                        new_phead |= Self::HAS_NEXT;
                    }
                } else {
                    // phead and chead are on different rounds, i.e., phead should remain behind chead, until chead can catch up.
                    if phead & pos_mask == chead & pos_mask {
                        return Err(val);
                    } else if phead & block_mask != chead & block_mask {
                        new_phead |= Self::HAS_NEXT;
                    }
                }
            }

            match self.phead().compare_exchange_weak(
                phead,
                new_phead,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(e) => phead = e,
            }

            backoff.spin();
        }

        let slot = unsafe {
            self.slots()
                .get_unchecked((phead & pos_mask) >> Self::SUBBLOCK_SHIFT)
        };
        let turn = self.turn(phead, WRITE);
        self.wait_for_turn(slot, turn, &backoff);

        unsafe { slot.write(val) };
        let previous = slot.sequence.fetch_add(1, Ordering::Release);
        debug_assert_eq!(previous, turn);

        Ok(())
    }

    pub fn pop(&self) -> Option<T> {
        let backoff = B::new();
        let subblock_mask = self.subblock_mask;
        let block_mask = self.block_mask;
        let pos_mask = self.pos_mask;
        let wrap_mask = self.wrap_mask;
        let mut chead = self.chead().load(Ordering::Acquire);
        let mut new_chead;

        loop {
            new_chead = chead + Self::INCR;

            if chead & subblock_mask == subblock_mask {
                new_chead &= !Self::HAS_NEXT;
            }

            if chead & pos_mask == pos_mask {
                let next_version = self.next_version(chead);
                new_chead &= !(wrap_mask | self.version_mask);
                new_chead ^= Self::HEAD_POLARITY;
                new_chead |= next_version;
            }

            if chead & Self::HAS_NEXT == 0 {
                fence(Ordering::SeqCst);
                let phead = self.phead().load(Ordering::Relaxed);

                if chead & Self::HEAD_POLARITY == phead & Self::HEAD_POLARITY {
                    if chead & pos_mask == phead & pos_mask {
                        return None;
                    } else if chead & block_mask != phead & block_mask {
                        new_chead |= Self::HAS_NEXT;
                    }
                } else if !(chead & block_mask == block_mask && phead & block_mask == 0) {
                    new_chead |= Self::HAS_NEXT;
                }
            }

            match self.chead().compare_exchange_weak(
                chead,
                new_chead,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(e) => chead = e,
            }

            backoff.spin();
        }

        let slot = unsafe {
            self.slots()
                .get_unchecked((chead & pos_mask) >> Self::SUBBLOCK_SHIFT)
        };
        let turn = self.turn(chead, READ);
        self.wait_for_turn(slot, turn, &backoff);

        let value = unsafe { slot.read() };
        let previous = slot.sequence.fetch_add(1, Ordering::Release);
        debug_assert_eq!(previous, turn);

        Some(value)
    }
}

const fn round_up_to(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
    };

    const BLOCK_SIZE: usize = 64;
    const NUM_BLOCKS: usize = 32;
    const CAPACITY: usize = BLOCK_SIZE * NUM_BLOCKS;

    const MPMC_BLOCK_SIZE: usize = 8;
    const MPMC_NUM_BLOCKS: usize = 4;
    const MPMC_PRODUCERS: usize = 4;
    const MPMC_CONSUMERS: usize = 4;
    const MPMC_ITEMS_PER_PRODUCER: usize = 512;
    const MPMC_TOTAL_ITEMS: usize = MPMC_PRODUCERS * MPMC_ITEMS_PER_PRODUCER;
    const MPMC_ITEMS_PER_CONSUMER: usize = MPMC_TOTAL_ITEMS / MPMC_CONSUMERS;

    fn exercises_queue_instance<B: BackoffPolicy>(queue: &Beetle<'_, usize, B>) {
        assert_eq!(queue.pop(), None);

        for value in 0..CAPACITY {
            assert_eq!(queue.push(value), Ok(()));
        }

        assert_eq!(queue.push(CAPACITY), Err(CAPACITY));

        for value in 0..CAPACITY {
            assert_eq!(queue.pop(), Some(value));
        }

        assert_eq!(queue.pop(), None);

        for value in CAPACITY..CAPACITY * 3 {
            assert_eq!(queue.push(value), Ok(()));
            assert_eq!(queue.pop(), Some(value));
        }
    }

    fn exercises_mpmc_queue<B: BackoffPolicy + Send>(queue: &Beetle<'_, usize, B>) {
        assert_eq!(MPMC_TOTAL_ITEMS % MPMC_CONSUMERS, 0);

        let start = Barrier::new(MPMC_PRODUCERS + MPMC_CONSUMERS);
        let seen = (0..MPMC_TOTAL_ITEMS)
            .map(|_| AtomicUsize::new(0))
            .collect::<Vec<_>>();

        thread::scope(|scope| {
            for producer in 0..MPMC_PRODUCERS {
                let start = &start;

                scope.spawn(move || {
                    start.wait();

                    for offset in 0..MPMC_ITEMS_PER_PRODUCER {
                        queue.busy_wait_push(producer * MPMC_ITEMS_PER_PRODUCER + offset);
                    }
                });
            }

            for _ in 0..MPMC_CONSUMERS {
                let start = &start;
                let seen = &seen;

                scope.spawn(move || {
                    start.wait();

                    for _ in 0..MPMC_ITEMS_PER_CONSUMER {
                        let value = loop {
                            if let Some(value) = queue.pop() {
                                break value;
                            }

                            thread::yield_now();
                        };

                        assert!(
                            value < MPMC_TOTAL_ITEMS,
                            "popped out-of-range value {value}"
                        );
                        let previous = seen[value].fetch_add(1, Ordering::AcqRel);
                        assert_eq!(previous, 0, "popped duplicate value {value}");
                    }
                });
            }
        });

        for (value, seen) in seen.iter().enumerate() {
            assert_eq!(
                seen.load(Ordering::Acquire),
                1,
                "value {value} should be popped exactly once"
            );
        }

        assert_eq!(queue.pop(), None);
    }

    fn exercises_queue<B: BackoffPolicy>() {
        let queue = Beetle::<usize, B>::new(BLOCK_SIZE, NUM_BLOCKS);
        exercises_queue_instance(&queue);
    }

    #[test]
    fn crossbeam_backoff_queue() {
        exercises_queue::<Backoff>();
    }

    #[test]
    fn yield_backoff_queue() {
        exercises_queue::<YieldBackoff>();
    }

    #[test]
    fn borrowed_memory_queue() {
        let bytes = Beetle::<usize, YieldBackoff>::required_bytes(BLOCK_SIZE, NUM_BLOCKS);
        let align = Beetle::<usize, YieldBackoff>::required_alignment();
        let storage = AlignedBytes::new(bytes, align);
        let slice = unsafe { std::slice::from_raw_parts_mut(storage.as_ptr(), storage.len()) };
        let queue = unsafe { Beetle::<usize, YieldBackoff>::new_at(BLOCK_SIZE, NUM_BLOCKS, slice) };

        exercises_queue_instance(&queue);
    }

    #[test]
    fn single_slot_queue() {
        let queue = Beetle::<usize, YieldBackoff>::new(1, 1);

        assert_eq!(queue.pop(), None);
        assert_eq!(queue.push(0), Ok(()));
        assert_eq!(queue.push(1), Err(1));
        assert_eq!(queue.pop(), Some(0));
        assert_eq!(queue.pop(), None);

        for value in 1..128 {
            assert_eq!(queue.push(value), Ok(()));
            assert_eq!(queue.pop(), Some(value));
        }
    }

    #[test]
    fn mpmc_owned_memory_queue() {
        let queue = Beetle::<usize, YieldBackoff>::new(MPMC_BLOCK_SIZE, MPMC_NUM_BLOCKS);

        exercises_mpmc_queue(&queue);
    }

    #[test]
    fn mpmc_crossbeam_backoff_queue() {
        let queue = Beetle::<usize, Backoff>::new(MPMC_BLOCK_SIZE, MPMC_NUM_BLOCKS);

        exercises_mpmc_queue(&queue);
    }

    #[test]
    fn mpmc_single_slot_queue() {
        let queue = Beetle::<usize, YieldBackoff>::new(1, 1);

        exercises_mpmc_queue(&queue);
    }

    #[test]
    fn mpmc_borrowed_memory_queue() {
        let bytes = Beetle::<usize, YieldBackoff>::required_bytes(MPMC_BLOCK_SIZE, MPMC_NUM_BLOCKS);
        let align = Beetle::<usize, YieldBackoff>::required_alignment();
        let storage = AlignedBytes::new(bytes, align);
        let slice = unsafe { std::slice::from_raw_parts_mut(storage.as_ptr(), storage.len()) };
        let queue = unsafe {
            Beetle::<usize, YieldBackoff>::new_at(MPMC_BLOCK_SIZE, MPMC_NUM_BLOCKS, slice)
        };

        exercises_mpmc_queue(&queue);
    }
}
