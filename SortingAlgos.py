import time
from typing import List


class SortingAlgos:
    """
    Collection of basic sorting routines (used for comparison).
    """

    call_count: int = 0
    _merge_durations: List[float] = []
    merge_cost: int = 0  # total elements touched by merge steps

    # ---------- Simple sorts ----------

    @staticmethod
    def bubble_sort(nums: List[int]) -> List[int]:
        n = len(nums)
        b = nums.copy()

        for i in range(n):
            for j in range(0, n - i - 1):
                if b[j] > b[j + 1]:
                    b[j], b[j + 1] = b[j + 1], b[j]

        return b

    @staticmethod
    def insertion_sort(arr: List[int]) -> List[int]:
        n = len(arr)
        b = arr.copy()

        for i in range(1, n):
            temp = b[i]
            j = i - 1
            while j >= 0 and b[j] > temp:
                b[j + 1] = b[j]
                j -= 1
            b[j + 1] = temp

        return b

    # ---------- Counting / Radix ----------

    @staticmethod
    def count_sort(nums: List[int]) -> List[int]:
        if not nums:
            return []

        a = nums.copy()
        n = len(a)
        b = [0] * n

        k = max(a)
        count = [0] * (k + 1)

        for val in a:
            count[val] += 1

        for i in range(1, k + 1):
            count[i] += count[i - 1]

        for i in range(n - 1, -1, -1):
            val = a[i]
            count[val] -= 1
            b[count[val]] = val

        return b

    @staticmethod
    def radix_sort(nums: List[int]) -> List[int]:
        if not nums:
            return []

        a = nums.copy()
        n = len(a)
        b = [0] * n
        k = max(a)

        position = 1
        while k // position > 0:
            count = [0] * 10

            for i in range(n):
                digit = (a[i] // position) % 10
                count[digit] += 1

            for i in range(1, 10):
                count[i] += count[i - 1]

            for i in range(n - 1, -1, -1):
                digit = (a[i] // position) % 10
                count[digit] -= 1
                b[count[digit]] = a[i]

            for i in range(n):
                a[i] = b[i]

            position *= 10

        return b

    # ---------- Merge sort with timing + merge cost ----------

    @staticmethod
    def merge(arr: List[int], low: int, mid: int, high: int) -> None:
        """
        Merge two sorted segments arr[low:mid+1] and arr[mid+1:high+1] in-place.
        Also:
          - record duration of this merge
          - accumulate approximate merge cost (number of elements in this merge)
        """
        start_time = time.perf_counter()

        # merge cost = number of elements in the merged region
        SortingAlgos.merge_cost += (high - low + 1)

        temp: List[int] = []
        left = low
        right = mid + 1

        while left <= mid and right <= high:
            if arr[left] <= arr[right]:
                temp.append(arr[left])
                left += 1
            else:
                temp.append(arr[right])
                right += 1

        while left <= mid:
            temp.append(arr[left])
            left += 1

        while right <= high:
            temp.append(arr[right])
            right += 1

        for i, val in enumerate(temp):
            arr[low + i] = val

        end_time = time.perf_counter()
        duration = end_time - start_time
        SortingAlgos._merge_durations.append(duration)

    @staticmethod
    def merge_sort_recursive(arr: List[int], low: int, high: int) -> None:
        SortingAlgos.call_count += 1
        if low >= high:
            return

        mid = (low + high) // 2
        SortingAlgos.merge_sort_recursive(arr, low, mid)
        SortingAlgos.merge_sort_recursive(arr, mid + 1, high)
        SortingAlgos.merge(arr, low, mid, high)

    @staticmethod
    def merge_sort(arr: List[int]) -> List[int]:
        if not arr:
            return []
        b = arr.copy()
        SortingAlgos.merge_cost = 0  # reset cost per top-level call
        SortingAlgos._merge_durations.clear()
        SortingAlgos.call_count = 0

        SortingAlgos.merge_sort_recursive(b, 0, len(b) - 1)
        return b

    # ---------- Introspection helpers ----------

    @classmethod
    def reset_counter(cls) -> None:
        cls.call_count = 0

    @classmethod
    def get_call_count(cls) -> int:
        return cls.call_count

    @classmethod
    def get_merge_durations(cls) -> List[float]:
        return cls._merge_durations

    @classmethod
    def reset_merge_durations(cls) -> None:
        cls._merge_durations.clear()

    @classmethod
    def reset_merge_cost(cls) -> None:
        cls.merge_cost = 0

    @classmethod
    def get_merge_cost(cls) -> int:
        return cls.merge_cost
