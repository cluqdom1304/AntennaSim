//! Background computation, so the interface never waits for the physics.
//!
//! Two threads, each keeping only the most recent request ("latest wins"): while a slider
//! is being dragged, intermediate positions that arrive while a computation is running
//! are skipped instead of queued.
//!
//! - The **pattern** thread samples the 3D pattern grid (parallel, fast): it keeps the 3D
//!   view live while dragging, with a coarser grid ([`GridQuality::Preview`]) while a
//!   slider is held and the full one when it is released.
//! - The **summary** thread runs [`ViewSummary::compute`] (the CLI's computation:
//!   directivity, principal cuts, E- and H-planes), which takes longer for large arrays.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::model::{GridQuality, Params, PatternGrid, ViewSummary};

/// A result, tagged with the request that produced it.
#[derive(Debug)]
pub enum Output {
    Pattern {
        params: Params,
        quality: GridQuality,
        grid: PatternGrid,
        elapsed: Duration,
    },
    Summary {
        params: Params,
        summary: Option<Box<ViewSummary>>,
        elapsed: Duration,
    },
}

struct Slot<T> {
    request: Mutex<Option<T>>,
    ready: Condvar,
}

impl<T> Default for Slot<T> {
    fn default() -> Self {
        Self {
            request: Mutex::new(None),
            ready: Condvar::new(),
        }
    }
}

impl<T> Slot<T> {
    fn submit(&self, p: T) {
        *self.request.lock().expect("poisoned mutex") = Some(p);
        self.ready.notify_one();
    }

    fn take(&self) -> T {
        let mut g = self.request.lock().expect("poisoned mutex");
        loop {
            if let Some(p) = g.take() {
                return p;
            }
            g = self.ready.wait(g).expect("poisoned mutex");
        }
    }
}

/// Handle to the two worker threads. They run for the life of the program.
pub struct Workers {
    pattern: Arc<Slot<(Params, GridQuality)>>,
    summary: Arc<Slot<Params>>,
    results: Receiver<Output>,
}

impl std::fmt::Debug for Workers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Workers").finish_non_exhaustive()
    }
}

impl Workers {
    /// Starts the threads; `notify` is called after every result (to wake the UI).
    pub fn spawn(notify: impl Fn() + Send + Sync + 'static) -> Self {
        let notify = Arc::new(notify);
        let (tx, results) = channel();
        let pattern = Arc::new(Slot::default());
        let summary = Arc::new(Slot::default());
        spawn_loop(
            "pattern",
            &pattern,
            &tx,
            &notify,
            |(params, quality): (Params, GridQuality)| {
                let t = Instant::now();
                let grid = PatternGrid::compute(&params.radiator(), quality);
                Output::Pattern {
                    params,
                    quality,
                    grid,
                    elapsed: t.elapsed(),
                }
            },
        );
        spawn_loop("summary", &summary, &tx, &notify, |params: Params| {
            let t = Instant::now();
            let summary = ViewSummary::compute(&params.radiator()).map(Box::new);
            Output::Summary {
                params,
                summary,
                elapsed: t.elapsed(),
            }
        });
        Self {
            pattern,
            summary,
            results,
        }
    }

    /// Requests the 3D pattern of `params`, replacing any pending request.
    pub fn submit_pattern(&self, params: Params, quality: GridQuality) {
        self.pattern.submit((params, quality));
    }

    /// Requests the summary of `params`, replacing any pending request.
    pub fn submit_summary(&self, params: Params) {
        self.summary.submit(params);
    }

    /// Results that have arrived since the last call.
    pub fn poll(&self) -> Vec<Output> {
        self.results.try_iter().collect()
    }
}

fn spawn_loop<T: Send + 'static>(
    name: &str,
    slot: &Arc<Slot<T>>,
    tx: &Sender<Output>,
    notify: &Arc<impl Fn() + Send + Sync + 'static>,
    work: impl Fn(T) -> Output + Send + 'static,
) {
    let (slot, tx, notify) = (Arc::clone(slot), tx.clone(), Arc::clone(notify));
    std::thread::Builder::new()
        .name(format!("antennasim-{name}"))
        .spawn(move || {
            loop {
                let out = work(slot.take());
                if tx.send(out).is_err() {
                    return; // the UI is gone
                }
                notify();
            }
        })
        .expect("failed to start a worker thread");
}
