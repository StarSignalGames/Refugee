//! A cache with room for a fixed number of GPU things (such as descriptor sets), that gives up the
//! ones used longest ago to make room for new ones, never one a frame in flight may still read.

use std::collections::HashMap;
use std::hash::Hash;

use crate::renderer::FRAMES_IN_FLIGHT;

/// The values by key, each with the serial number of the last frame that used it.
pub(super) struct Recycler<K, V> {
    entries: HashMap<K, (V, u64)>,
    capacity: usize,
    /// How many times values were taken out: what a caller holding on to values (without `get`) checks.
    pub(super) evictions: u64,
}

impl<K: Hash + Eq + Clone, V> Recycler<K, V> {
    pub(super) fn new(capacity: usize) -> Self {
        Self { entries: HashMap::new(), capacity, evictions: 0 }
    }

    /// The value for `key`, marked as used by frame `now`.
    pub(super) fn get(&mut self, key: &K, now: u64) -> Option<&V> {
        let (value, used) = self.entries.get_mut(key)?;
        *used = now;
        Some(value)
    }

    /// Makes room for one more value while frame `now` is recorded. When the cache is full, takes out
    /// up to a quarter of it, the longest unused first, and returns them for the caller to free. A value
    /// used by this frame or one that may still be in flight stays. `None`: full, and nothing can go.
    pub(super) fn make_room(&mut self, now: u64) -> Option<Vec<V>> {
        if self.entries.len() < self.capacity {
            return Some(Vec::new());
        }
        let mut idle: Vec<(u64, K)> = self
            .entries
            .iter()
            .filter(|(_, (_, used))| used + FRAMES_IN_FLIGHT as u64 <= now)
            .map(|(key, (_, used))| (*used, key.clone()))
            .collect();
        if idle.is_empty() {
            return None;
        }
        idle.sort_by_key(|(used, _)| *used);
        idle.truncate((self.capacity / 4).max(1));
        self.evictions += 1;
        Some(idle.into_iter().filter_map(|(_, key)| self.entries.remove(&key).map(|(value, _)| value)).collect())
    }

    /// Adds a value used by frame `now`. Call [`make_room`](Self::make_room) first.
    pub(super) fn insert(&mut self, key: K, value: V, now: u64) {
        self.entries.insert(key, (value, now));
    }

    /// Takes every value out, to free them.
    pub(super) fn drain(&mut self) -> impl Iterator<Item = V> + '_ {
        self.entries.drain().map(|(_, (value, _))| value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_value_each_frame_never_runs_out_of_room() {
        let mut cache = Recycler::new(8);
        let mut freed = 0;
        for frame in 0..1000u64 {
            assert!(cache.get(&frame, frame).is_none());
            freed += cache.make_room(frame).expect("older values can go").len();
            cache.insert(frame, frame, frame);
            assert!(cache.entries.len() <= 8);
        }
        assert_eq!(freed + cache.entries.len(), 1000);
    }

    #[test]
    fn the_longest_unused_go_first_and_a_used_one_stays() {
        let mut cache = Recycler::new(4);
        for key in 0..4u64 {
            cache.insert(key, key, key);
        }
        assert!(cache.get(&0, 10).is_some()); // the oldest, used again
        assert_eq!(cache.make_room(10), Some(vec![1]));
        assert!(cache.get(&0, 10).is_some());
    }

    #[test]
    fn values_that_frames_in_flight_may_read_are_kept() {
        let mut cache = Recycler::new(2);
        let now = 5;
        cache.insert(1, 1, now);
        cache.insert(2, 2, now + 1 - FRAMES_IN_FLIGHT as u64);
        assert_eq!(cache.make_room(now), None);
        assert_eq!(cache.make_room(now + 1).map(|freed| freed.len()), Some(1));
    }
}
