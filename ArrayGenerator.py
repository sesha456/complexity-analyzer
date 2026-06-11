import random
from typing import List, Optional

import numpy as np


class ArrayGenerator:
    @staticmethod
    def generate_random_array(n: int, max_value: int) -> List[int]:
        """Random integers in [0, max_value)."""
        return [random.randrange(max_value) for _ in range(n)]

    @staticmethod
    def generate_random_array_range(n: int, min_value: int, max_value: int) -> List[int]:
        """Random integers in [min_value, max_value)."""
        return [random.randrange(min_value, max_value) for _ in range(n)]

    @staticmethod
    def generate_sorted_array(n: int) -> List[int]:
        """0, 1, 2, ..., n-1."""
        return list(range(n))

    @staticmethod
    def generate_reverse_sorted_array(n: int) -> List[int]:
        """n-1, n-2, ..., 0."""
        return list(range(n - 1, -1, -1))

    @staticmethod
    def generate_array_with_duplicates(n: int, unique_values: int) -> List[int]:
        """
        Length n array, but values drawn from only `unique_values` distinct integers.
        """
        return [random.randrange(unique_values) for _ in range(n)]

    @staticmethod
    def generate_skewed_two_block(
        size: int,
        split_ratio: float,
        gap_multiplier: float
    ) -> List[int]:
        """
        Generate an array consisting of two value-blocks:
        - Block 1: low values
        - Block 2: higher values, separated by a 'gap' from block 1.

        This lets you create skewed distributions to stress merge-based sorts.
        """
        if not (0 < split_ratio < 1):
            raise ValueError("split_ratio must be between 0 and 1 (exclusive).")
        if gap_multiplier <= 1:
            raise ValueError("gap_multiplier must be greater than 1 to create a gap.")
        if size <= 0:
            return []

        # How many elements go into the first (low) block
        block1_count = int(size * split_ratio)
        if size == 1:
            block1_count = 1
        elif block1_count == 0:
            block1_count = 1
        elif block1_count == size:
            block1_count = size - 1

        block2_count = size - block1_count

        # Upper bound for the overall values
        max_possible_value = size * 2 if size > 0 else 1

        # First block spans roughly the lower `split_ratio` fraction
        upper_limit_block1 = int(max_possible_value * split_ratio)
        if upper_limit_block1 < 1:
            upper_limit_block1 = 1

        block1_values = np.random.randint(
            0, upper_limit_block1 + 1, block1_count
        ).tolist()

        # Second block starts after a gap above block1
        lower_limit_block2 = int(upper_limit_block1 * gap_multiplier)
        if lower_limit_block2 <= upper_limit_block1:
            lower_limit_block2 = upper_limit_block1 + 1

        # If we pushed the start too far, pull it back a bit
        if lower_limit_block2 > max_possible_value:
            if max_possible_value > 10:
                lower_limit_block2 = max_possible_value - (max_possible_value // 10)
            else:
                lower_limit_block2 = upper_limit_block1 + 1

            if lower_limit_block2 <= upper_limit_block1:
                lower_limit_block2 = upper_limit_block1 + 1

        block2_values = np.random.randint(
            lower_limit_block2, max_possible_value + 1, block2_count
        ).tolist()

        skewed_array = block1_values + block2_values
        random.shuffle(skewed_array)
        return skewed_array

    @staticmethod
    def split_into_chunks(array: List[int], num_chunks: int) -> List[List[int]]:
        """
        Split an array into at most `num_chunks` contiguous pieces,
        sizes as even as possible.
        """
        length = len(array)
        if num_chunks <= 0:
            return [array[:]]

        base_chunk_size = (length + num_chunks - 1) // num_chunks
        chunks: List[List[int]] = []

        for i in range(num_chunks):
            start = i * base_chunk_size
            end = min(start + base_chunk_size, length)
            if start >= length:
                chunks.append([])
            else:
                chunks.append(array[start:end])

        return chunks

    @staticmethod
    def print_array_info(array: List[int], label: Optional[str] = None) -> None:
        """
        Quick summary: size, min/max, and either full values or
        first/last 10 elements if it's large.
        """
        if label:
            print(f"{label}:")
        print(f"  Size: {len(array)}")

        if not array:
            return

        min_val = min(array)
        max_val = max(array)
        print(f"  Range: [{min_val}, {max_val}]")

        if len(array) <= 20:
            print(f"  Values: {array}")
        else:
            first_10 = array[:10]
            last_10 = array[-10:]
            print(f"  First 10: {first_10}")
            print(f"  Last 10: {last_10}")
