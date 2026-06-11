import math
import random
import time
from typing import List, Optional


class Run:
    def __init__(self, base: int, length: int):
        self.base = base
        self.len = length

    def __repr__(self) -> str:
        return f"Run(base={self.base}, len={self.len})"


class AdaptiveShiversSort:
    MIN_MERGE = 32

    # merge cost across all merges for the current run of the algorithm
    merge_cost: int = 0

    def __init__(self):
        # stack of discovered runs (like TimSort)
        self.stack: List[Run] = []

    # ----- merge-cost helpers -----

    @staticmethod
    def reset_merge_cost() -> None:
        AdaptiveShiversSort.merge_cost = 0

    @staticmethod
    def get_merge_cost() -> int:
        return AdaptiveShiversSort.merge_cost

    # ----- basic helpers -----

    @staticmethod
    def min_run_length(n: int) -> int:
        r = 0
        while n >= AdaptiveShiversSort.MIN_MERGE:
            r |= n & 1
            n >>= 1
        return n + r

    @staticmethod
    def insertion_sort(arr: List, left: int, right: int) -> None:
        for i in range(left + 1, right + 1):
            key = arr[i]
            j = i - 1
            while j >= left and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key

    @staticmethod
    def reverse_range(arr: List, left: int, right: int) -> None:
        while left < right:
            arr[left], arr[right] = arr[right], arr[left]
            left += 1
            right -= 1

    @staticmethod
    def merge(arr: List, base1: int, len1: int, base2: int, len2: int) -> None:
        """
        Merge two consecutive runs:
          - Run1: arr[base1 : base1 + len1]
          - Run2: arr[base2 : base2 + len2]

        Also accumulate merge_cost as total elements in both runs.
        """
        # cost is proportional to total elements being merged
        AdaptiveShiversSort.merge_cost += (len1 + len2)

        # Copy first run to temp
        temp = arr[base1:base1 + len1]

        i = 0                 # index in temp
        j = base2             # index in second run
        k = base1             # write index

        # standard merge
        while i < len1 and j < base2 + len2:
            if temp[i] <= arr[j]:
                arr[k] = temp[i]
                i += 1
            else:
                arr[k] = arr[j]
                j += 1
            k += 1

        # remaining items from temp
        while i < len1:
            arr[k] = temp[i]
            i += 1
            k += 1

    @staticmethod
    def get_level(length: int) -> int:
        """
        Level ℓ = floor(log2(length)), used for the merge policy.
        Empty/invalid runs get -inf so they never trigger merges.
        """
        if length <= 0:
            return float("-inf")
        return length.bit_length() - 1

    # ----- run discovery & stack policy -----

    def discover_next_run(
        self,
        arr: List,
        start: int,
        n: int,
        min_run: int
    ) -> Optional[Run]:
        """
        Find the next monotone run starting at `start`:
          - Detect ascending/descending
          - Reverse descending
          - Extend small runs with insertion sort up to `min_run`
        """
        if start >= n:
            return None

        if start == n - 1:
            return Run(start, 1)

        run_end = start + 1

        # check if descending
        if arr[start] > arr[start + 1]:
            # strictly descending run
            while run_end < n and arr[run_end - 1] > arr[run_end]:
                run_end += 1
            # reverse so it becomes ascending
            AdaptiveShiversSort.reverse_range(arr, start, run_end - 1)
        else:
            # non-decreasing run
            while run_end < n and arr[run_end - 1] <= arr[run_end]:
                run_end += 1

        run_len = run_end - start

        # extend run to at least min_run
        if run_len < min_run:
            force = min(min_run, n - start)
            AdaptiveShiversSort.insertion_sort(arr, start, start + force - 1)
            run_len = force

        return Run(start, run_len)

    def should_merge(self) -> bool:
        """
        Check Algorithm 1 condition:

            ℓ_{h-2} ≤ max(ℓ_{h-1}, ℓ_h)

        where ℓ_i is the level of run R_i and h is stack height.
        """
        h = len(self.stack)
        if h < 3:
            return False

        r_h_minus_2 = self.stack[h - 3]
        r_h_minus_1 = self.stack[h - 2]
        r_h = self.stack[h - 1]

        level_h_minus_2 = AdaptiveShiversSort.get_level(r_h_minus_2.len)
        level_h_minus_1 = AdaptiveShiversSort.get_level(r_h_minus_1.len)
        level_h = AdaptiveShiversSort.get_level(r_h.len)

        return level_h_minus_2 <= max(level_h_minus_1, level_h)

    def merge_at(self, arr: List, i: int) -> None:
        """
        Merge runs at positions i and i+1 on the stack.
        The merged run replaces stack[i]; stack[i+1] is removed.
        """
        run1 = self.stack[i]
        run2 = self.stack[i + 1]

        AdaptiveShiversSort.merge(arr, run1.base, run1.len, run2.base, run2.len)

        # combined run
        self.stack[i] = Run(run1.base, run1.len + run2.len)
        del self.stack[i + 1]

    def merge_collapse(self, arr: List, more_runs: bool) -> None:
        """
        Main merge phase during run discovery (Algorithm 1, lines 3-9).
        """
        while True:
            h = len(self.stack)

            if self.should_merge():
                # Merge R_{h-2} and R_{h-1}
                self.merge_at(arr, h - 3)
            elif more_runs:
                # more runs to discover; pause merge and go back to discovery
                break
            else:
                # stack stable and no new runs coming
                break

    def merge_force_collapse(self, arr: List) -> None:
        """
        Final collapse of all runs on the stack (Algorithm 1, lines 10-11).
        """
        while len(self.stack) > 1:
            h = len(self.stack)
            self.merge_at(arr, h - 2)

    # ----- public API -----

    def sort(self, arr: List) -> List:
        """
        Sort `arr` in-place using Adaptive Shivers Sort and return it.
        """
        n = len(arr)
        if n < 2:
            return arr

        # reset state
        self.stack = []

        # standard min_run computation used by Shivers/Tim-like sorts
        min_run = AdaptiveShiversSort.min_run_length(AdaptiveShiversSort.MIN_MERGE)

        # Phase 1: discover runs + policy merges
        pos = 0
        while pos < n:
            run = self.discover_next_run(arr, pos, n, min_run)
            if run is None:
                break

            self.stack.append(run)
            pos += run.len

            # merge while conditions hold
            self.merge_collapse(arr, pos < n)

        # Phase 2: collapse remaining runs
        self.merge_force_collapse(arr)

        return arr

    @classmethod
    def sort_array(cls, arr: List) -> List:
        """
        Convenience wrapper: create a sorter and sort `arr`.
        """
        sorter = cls()
        return sorter.sort(arr)

    @staticmethod
    def is_sorted(arr: List) -> bool:
        if len(arr) <= 1:
            return True
        return all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1))
