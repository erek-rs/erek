//! Object-safe, `std`-only deterministic chunked execution abstraction (`N20`).
//!
//! `erek-ir` remains `100%` `rayon`-free at Layer 2 so library callers never
//! pull in or configure a global thread pool by merely depending on the IR.
//! Higher-level engines (`erek`, `erek-cli`, or custom host applications) inject
//! an [`Executor`] (defaulting to zero-overhead [`Serial`] / [`SERIAL`]) into
//! parallel-capable passes such as [`crate::verify_module_with_exec`], while
//! [`map_chunks_ordered`] and [`map_ordered`] collect per-chunk outputs strictly
//! in ascending `0..num_chunks` index order (`N20`).

use core::fmt;
use core::ops::Range;
use std::sync::{Mutex, OnceLock};

/// Object-safe chunked work-execution backend (`&dyn Executor`).
///
/// Implementations execute chunk indices `0..num_chunks` synchronously before
/// returning from [`Self::for_each_chunk`], either serially on the calling
/// thread ([`Serial`]) or concurrently across a bounded worker pool.
pub trait Executor: fmt::Debug + Send + Sync {
    /// Target hardware/worker concurrency level (`1` for serial execution).
    fn parallelism(&self) -> usize {
        1
    }

    /// Execute `run_chunk(chunk_idx)` for each `chunk_idx` in `0..num_chunks`.
    ///
    /// All spawned chunk tasks must finish before `for_each_chunk` returns.
    fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync));
}

/// Zero-overhead single-threaded [`Executor`] running chunks sequentially on the
/// current thread with zero heap allocations or thread spawns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Serial;

/// Shared `const` [`Serial`] executor (`&SERIAL` coerces to `&dyn Executor`).
pub const SERIAL: Serial = Serial;

impl Executor for Serial {
    #[inline]
    fn parallelism(&self) -> usize {
        1
    }

    #[inline]
    fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync)) {
        for ci in 0..num_chunks {
            run_chunk(ci);
        }
    }
}

/// Partitioning geometry produced by [`chunk_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkLayout {
    /// Maximum number of items per chunk (`>= 1`).
    pub chunk_len: usize,
    /// Number of non-empty chunks covering `0..total_items` (`0` iff `total_items == 0`).
    pub num_chunks: usize,
}

/// Compute a deterministic chunk layout over `0..total_items`.
///
/// Targets `parallelism.max(1) * 4` chunks for load balance when
/// `parallelism > 1` (or `1` contiguous chunk when `parallelism <= 1`), clamped
/// below by `min_chunk_len.max(1)` so small inputs do not over-shard.
#[must_use]
#[inline]
pub fn chunk_layout(total_items: usize, parallelism: usize, min_chunk_len: usize) -> ChunkLayout {
    let min_floor = min_chunk_len.max(1);
    if total_items == 0 {
        return ChunkLayout {
            chunk_len: min_floor,
            num_chunks: 0,
        };
    }
    if parallelism <= 1 {
        return ChunkLayout {
            chunk_len: total_items.max(min_floor),
            num_chunks: 1,
        };
    }
    let target_chunks = parallelism.saturating_mul(4).max(1);
    let chunk_len = total_items.div_ceil(target_chunks).max(min_floor);
    let num_chunks = total_items.div_ceil(chunk_len);
    ChunkLayout {
        chunk_len,
        num_chunks,
    }
}

/// Partition `0..total_items` via [`chunk_layout`], execute `run_chunk(start..end)`
/// across `exec`, and return chunk results strictly in ascending `0..num_chunks`
/// order (`N20`).
///
/// Fast-paths directly without [`OnceLock`] allocation when `total_items == 0`,
/// `exec.parallelism() <= 1`, or `num_chunks <= 1`. If a custom [`Executor`]
/// skips any chunk index, that missing chunk is evaluated deterministically in
/// ascending order on the calling thread rather than panicking.
pub fn map_chunks_ordered<R, F>(
    exec: &dyn Executor,
    total_items: usize,
    min_chunk_len: usize,
    run_chunk: F,
) -> Vec<R>
where
    R: Send,
    F: Fn(Range<usize>) -> R + Sync,
{
    if total_items == 0 {
        return Vec::new();
    }
    let par = exec.parallelism();
    let layout = chunk_layout(total_items, par, min_chunk_len);
    if par <= 1 || layout.num_chunks <= 1 {
        return vec![run_chunk(0..total_items)];
    }

    // Wrap `R` in `Mutex<Option<R>>` so `OnceLock` is `Sync` for every `R: Send`
    // (including `Send + !Sync` types such as `Cell<T>`), while keeping per-chunk
    // slot writes lock-free via `OnceLock::set` and reads zero-lock via `take` + `into_inner`.
    let slots: Vec<OnceLock<Mutex<Option<R>>>> = std::iter::repeat_with(OnceLock::new)
        .take(layout.num_chunks)
        .collect();
    exec.for_each_chunk(layout.num_chunks, &|ci| {
        if let Some(slot) = slots.get(ci)
            && slot.get().is_none()
        {
            let start = ci * layout.chunk_len;
            if start < total_items {
                let end = total_items.min(start.saturating_add(layout.chunk_len));
                let _ = slot.set(Mutex::new(Some(run_chunk(start..end))));
            }
        }
    });

    let mut out = Vec::with_capacity(layout.num_chunks);
    for (ci, mut slot) in slots.into_iter().enumerate() {
        let existing = slot
            .take()
            .and_then(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()));
        let val = match existing {
            Some(v) => v,
            None => {
                let start = ci * layout.chunk_len;
                let end = total_items.min(start.saturating_add(layout.chunk_len));
                run_chunk(start..end)
            }
        };
        out.push(val);
    }
    out
}

/// Apply `f(index, &item)` across `items` using `exec` with chunks of at least
/// `min_chunk_len.max(1)` items and collect results strictly in `0..items.len()`
/// order (`N20`).
pub fn map_ordered<T, R, F>(exec: &dyn Executor, items: &[T], min_chunk_len: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let total = items.len();
    if total == 0 {
        return Vec::new();
    }
    let min_floor = min_chunk_len.max(1);
    if exec.parallelism() <= 1 || total <= min_floor {
        let mut out = Vec::with_capacity(total);
        for (idx, item) in items.iter().enumerate() {
            out.push(f(idx, item));
        }
        return out;
    }

    let chunks = map_chunks_ordered(exec, total, min_floor, |range| {
        let mut part = Vec::with_capacity(range.len());
        for idx in range {
            part.push(f(idx, &items[idx]));
        }
        part
    });
    let mut out = Vec::with_capacity(total);
    for part in chunks {
        out.extend(part);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Multi-thread `std::thread::scope` test executor that pulls chunks in
    /// **descending** index order (`num_chunks - 1` down to `0`) so completion
    /// order is deliberately inverted relative to `N20` output order.
    #[derive(Debug)]
    struct ReverseScopedExecutor {
        threads: usize,
    }

    impl Executor for ReverseScopedExecutor {
        fn parallelism(&self) -> usize {
            self.threads
        }

        fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync)) {
            if num_chunks == 0 {
                return;
            }
            let cursor = AtomicUsize::new(0);
            let workers = self.threads.max(1).min(num_chunks);
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        loop {
                            let step = cursor.fetch_add(1, Ordering::Relaxed);
                            if step >= num_chunks {
                                break;
                            }
                            let ci = num_chunks - 1 - step;
                            run_chunk(ci);
                        }
                    });
                }
            });
        }
    }

    /// Adversarial executor that skips odd chunks, double-invokes chunk `0`,
    /// and passes an out-of-bounds chunk index (`num_chunks + 7`).
    #[derive(Debug)]
    struct AdversarialPartialExecutor;

    impl Executor for AdversarialPartialExecutor {
        fn parallelism(&self) -> usize {
            4
        }

        fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync)) {
            run_chunk(num_chunks + 7);
            for ci in (0..num_chunks).step_by(2) {
                run_chunk(ci);
            }
            if num_chunks > 0 {
                run_chunk(0);
            }
        }
    }

    #[test]
    fn chunk_layout_respects_min_floor_and_parallelism_targets() {
        assert_eq!(
            chunk_layout(0, 8, 0),
            ChunkLayout {
                chunk_len: 1,
                num_chunks: 0
            }
        );
        assert_eq!(
            chunk_layout(100, 1, 16),
            ChunkLayout {
                chunk_len: 100,
                num_chunks: 1
            }
        );
        assert_eq!(
            chunk_layout(50, 8, 64),
            ChunkLayout {
                chunk_len: 64,
                num_chunks: 1
            }
        );
        assert_eq!(
            chunk_layout(500, 8, 64),
            ChunkLayout {
                chunk_len: 64,
                num_chunks: 8
            }
        );
        let large = chunk_layout(3_200, 4, 64);
        assert_eq!(large.num_chunks, 16);
        assert_eq!(large.chunk_len, 200);
    }

    #[test]
    fn executor_object_safety_and_reverse_scoped_map_parity() {
        let serial_ref: &dyn Executor = &SERIAL;
        assert_eq!(serial_ref.parallelism(), 1);

        let rev = ReverseScopedExecutor { threads: 4 };
        let par_ref: &dyn Executor = &rev;
        assert_eq!(par_ref.parallelism(), 4);

        let items: Vec<u32> = (0..257).collect();
        let expected: Vec<(usize, u32)> = items
            .iter()
            .enumerate()
            .map(|(i, &x)| (i, x.wrapping_mul(3).wrapping_add(1)))
            .collect();

        let got_serial = map_ordered(serial_ref, &items, 16, |i, &x| {
            (i, x.wrapping_mul(3).wrapping_add(1))
        });
        let got_par = map_ordered(par_ref, &items, 16, |i, &x| {
            (i, x.wrapping_mul(3).wrapping_add(1))
        });
        assert_eq!(got_serial, expected);
        assert_eq!(got_par, expected);

        assert!(map_ordered(par_ref, &[] as &[u32], 16, |i, &x| (i, x)).is_empty());
        assert!(map_chunks_ordered(par_ref, 0, 16, |r| r.len()).is_empty());

        // Verify `R: Send` without `R: Sync` (`Cell<usize>` is `Send + !Sync`) works across threads.
        let non_sync_cells: Vec<core::cell::Cell<usize>> =
            map_ordered(par_ref, &items, 16, |i, &x| {
                core::cell::Cell::new(i + x as usize)
            });
        assert_eq!(non_sync_cells.len(), items.len());
        for (i, cell) in non_sync_cells.iter().enumerate() {
            assert_eq!(cell.get(), i * 2);
        }
    }

    #[test]
    fn skipped_duplicate_and_oob_chunks_fall_back_deterministically() {
        let adv: &dyn Executor = &AdversarialPartialExecutor;
        let items: Vec<u32> = (0..100).collect();
        let calls = AtomicUsize::new(0);
        let chunks = map_chunks_ordered(adv, items.len(), 8, |range| {
            calls.fetch_add(1, Ordering::Relaxed);
            range.collect::<Vec<usize>>()
        });
        let flat: Vec<usize> = chunks.into_iter().flatten().collect();
        assert_eq!(flat, (0..100).collect::<Vec<usize>>());

        let mapped = map_ordered(adv, &items, 8, |idx, &v| (idx, v + 10));
        let expected: Vec<(usize, u32)> = (0..100).map(|i| (i, i as u32 + 10)).collect();
        assert_eq!(mapped, expected);
    }
}
