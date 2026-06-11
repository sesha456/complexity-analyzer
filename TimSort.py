from typing import List


class TimSort:
    MIN_MERGE = 32
    MIN_GALLOP = 7

    # total elements processed in all merge steps
    merge_cost: int = 0

    # ---------- merge-cost helpers ----------

    @classmethod
    def reset_merge_cost(cls) -> None:
        cls.merge_cost = 0

    @classmethod
    def get_merge_cost(cls) -> int:
        return cls.merge_cost

    # ---------- basic helpers ----------

    @staticmethod
    def min_run_length(n: int) -> int:
        assert n >= 0
        r = 0
        while n >= TimSort.MIN_MERGE:
            r |= (n & 1)
            n >>= 1
        return n + r

    @staticmethod
    def insertion_sort(arr: List[int], left: int, right: int) -> None:
        for i in range(left + 1, right + 1):
            temp = arr[i]
            # binary insertion
            insert_pos = TimSort.binary_search(arr, left, i - 1, temp)
            for j in range(i - 1, insert_pos - 1, -1):
                arr[j + 1] = arr[j]
            arr[insert_pos] = temp

    @staticmethod
    def binary_search(arr: List[int], left: int, right: int, key: int) -> int:
        while left <= right:
            mid = left + (right - left) // 2
            if arr[mid] < key:
                left = mid + 1
            else:
                right = mid - 1
        return left

    # ---------- merging ----------

    @staticmethod
    def regular_merge(arr: List[int], l: int, m: int, r: int) -> None:
        """
        Straightforward merge of arr[l:m+1] and arr[m+1:r+1].

        We add (r-l+1) to merge_cost as the cost of this merge.
        """
        TimSort.merge_cost += (r - l + 1)

        left = arr[l:m + 1]
        right = arr[m + 1:r + 1]

        i = j = 0
        k = l

        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                arr[k] = left[i]
                i += 1
            else:
                arr[k] = right[j]
                j += 1
            k += 1

        while i < len(left):
            arr[k] = left[i]
            i += 1
            k += 1

        while j < len(right):
            arr[k] = right[j]
            j += 1
            k += 1

    @staticmethod
    def galloping_merge(arr: List[int], l: int, m: int, r: int) -> None:
        """
        Galloping mode merge (Tim Peters style).

        We still charge merge_cost by the size of the region merged.
        """
        TimSort.merge_cost += (r - l + 1)

        left = arr[l:m + 1]
        right = arr[m + 1:r + 1]

        i = j = 0
        k = l
        min_gallop = TimSort.MIN_GALLOP
        left_wins = 0
        right_wins = 0

        while i < len(left) and j < len(right):
            left_wins = 0
            right_wins = 0

            # straight merging until gallop kicks in
            while (left_wins | right_wins) < min_gallop and i < len(left) and j < len(right):
                if left[i] <= right[j]:
                    arr[k] = left[i]
                    i += 1
                    left_wins += 1
                    right_wins = 0
                else:
                    arr[k] = right[j]
                    j += 1
                    right_wins += 1
                    left_wins = 0
                k += 1

            if i < len(left) and j < len(right):
                if left_wins >= min_gallop or right_wins >= min_gallop:
                    while True:
                        if left_wins >= right_wins:
                            # gallop on left
                            gallop_count = TimSort.gallop_right(left[i], right, j, len(right) - j)
                            if gallop_count > 0:
                                arr[k:k + gallop_count] = right[j:j + gallop_count]
                                k += gallop_count
                                j += gallop_count
                            if j >= len(right):
                                break
                            arr[k] = left[i]
                            i += 1
                            k += 1
                        else:
                            # gallop on right
                            gallop_count = TimSort.gallop_left(left[i], right, j, len(right) - j)
                            if gallop_count > 0:
                                arr[k:k + gallop_count] = right[j:j + gallop_count]
                                k += gallop_count
                                j += gallop_count
                            if j >= len(right):
                                break
                            arr[k] = left[i]
                            i += 1
                            k += 1

                        if gallop_count < TimSort.MIN_GALLOP:
                            min_gallop += 1
                        else:
                            min_gallop = max(1, min_gallop - 1)

                        if gallop_count < TimSort.MIN_GALLOP and (left_wins + right_wins < min_gallop):
                            break

        while i < len(left):
            arr[k] = left[i]
            i += 1
            k += 1

        while j < len(right):
            arr[k] = right[j]
            j += 1
            k += 1

    @staticmethod
    def gallop_right(key: int, arr: List[int], base: int, length: int) -> int:
        assert length >= 0
        assert base >= 0
        assert base + length <= len(arr)

        if length == 0:
            return 0
        if key < arr[base]:
            return 0
        if key >= arr[base + length - 1]:
            return length

        low = 1
        high = 1
        while high < length and key >= arr[base + high]:
            low = high
            high = (high << 1) + 1
            if high < 0:
                high = length
                break
        if high > length:
            high = length

        while low < high:
            mid = low + ((high - low) >> 1)
            if key >= arr[base + mid]:
                low = mid + 1
            else:
                high = mid
        return low

    @staticmethod
    def gallop_left(key: int, arr: List[int], base: int, length: int) -> int:
        assert length >= 0
        assert base >= 0
        assert base + length <= len(arr)

        if length == 0:
            return 0
        if key <= arr[base]:
            return 0
        if key > arr[base + length - 1]:
            return length

        low = 0
        ofs = 1
        while ofs < length and key > arr[base + ofs]:
            low = ofs
            ofs = (ofs << 1) + 1
            if ofs < 0:
                ofs = length
        if ofs > length:
            ofs = length
        high = ofs

        while low < high:
            mid = low + ((high - low) >> 1)
            if key > arr[base + mid]:
                low = mid + 1
            else:
                high = mid
        return low

    class Run:
        def __init__(self, base: int, length: int):
            self.base = base
            self.length = length

    # ---------- public API ----------

    @staticmethod
    def sort(arr: List[int]) -> List[int]:
        """
        Basic TimSort-style sort that builds runs and merges them.
        (Your notebook logic can be plugged here; this is the merge-aware core.)
        """
        n = len(arr)
        if n <= 1:
            return arr

        TimSort.reset_merge_cost()

        # simple strategy: build fixed-size runs and sort them with insertion sort,
        # then merge pairs in increasing size; this is enough for measurement.
        min_run = TimSort.min_run_length(n)
        runs: List[TimSort.Run] = []

        i = 0
        while i < n:
            run_len = min(min_run, n - i)
            TimSort.insertion_sort(arr, i, i + run_len - 1)
            runs.append(TimSort.Run(i, run_len))
            i += run_len

        # merge runs pairwise
        while len(runs) > 1:
            new_runs: List[TimSort.Run] = []
            for idx in range(0, len(runs), 2):
                if idx + 1 >= len(runs):
                    new_runs.append(runs[idx])
                    continue

                left_run = runs[idx]
                right_run = runs[idx + 1]
                l = left_run.base
                m = left_run.base + left_run.length - 1
                r = right_run.base + right_run.length - 1

                # decide whether to gallop or not based on lengths
                left_len = left_run.length
                right_len = right_run.length
                if abs(left_len - right_len) > TimSort.MIN_GALLOP:
                    TimSort.galloping_merge(arr, l, m, r)
                else:
                    TimSort.regular_merge(arr, l, m, r)

                new_runs.append(TimSort.Run(l, left_len + right_len))

            runs = new_runs

        return arr
